"""QLoRA fine-tuning for InternVL3.5 on Twitter2015 aspect sentiment."""
import argparse
import json
import logging
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from twitter2015_expression import (
    PERSPECTIVE_PROMPTS,
    PROMPT,
    load_image,
    parse_absa,
    perspective_prompt,
    readable_text,
)

LABEL_TO_OPTION = {"positive": "A", "neutral": "B", "negative": "C"}


class TwitterDataset(Dataset):
    def __init__(self, data_root, split, tokenizer, max_tiles, limit=0, perspective=""):
        self.root = Path(data_root)
        self.tokenizer = tokenizer
        self.perspective = perspective
        self.rows = parse_absa(self.root / "absa" / f"{split}.txt")
        if limit:
            self.rows = self.rows[:limit]
        self.max_tiles = max_tiles

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        image_name, masked_text, aspect, label = self.rows[idx]
        text = readable_text(masked_text, aspect)
        image_path = self.root / "images" / image_name
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        pixels = load_image(image_path, max_num=self.max_tiles)
        # Gold data supplies a polarity but no quote span, so each perspective
        # LoRA learns its own prompt while supervising only the gold option token.
        if self.perspective:
            prompt = perspective_prompt(self.perspective, text, aspect)
        else:
            prompt = PROMPT.format(text=text[:800], aspect=aspect)
        conv = self.model_template.copy()
        conv.append_message(conv.roles[0], '<image>\n' + prompt)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()
        image_tokens = '<img>' + '<IMG_CONTEXT>' * (self.num_image_token * len(pixels)) + '</img>'
        prompt_text = prompt_text.replace('<image>', image_tokens, 1)
        option = LABEL_TO_OPTION[label]
        full_text = prompt_text + option
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False).input_ids
        encoded = self.tokenizer(full_text, add_special_tokens=False, return_tensors='pt')
        input_ids = encoded.input_ids[0]
        if input_ids[:len(prompt_ids)].tolist() != prompt_ids:
            raise RuntimeError('Tokenizer prefix changed between prompt and target encoding')
        answer_ids = input_ids[len(prompt_ids):]
        if answer_ids.numel() != 1:
            raise RuntimeError(f'Expected one answer token for {option}, got {answer_ids.tolist()}')
        labels = torch.full_like(input_ids, -100)
        labels[len(prompt_ids)] = answer_ids[0]
        labels[input_ids == self.img_context_id] = -100
        if (labels != -100).sum().item() != 1:
            raise RuntimeError('Training sample must contain exactly one supervised answer token')
        return pixels, input_ids, labels


def collate(batch, pad_id):
    pixels, ids, labels = zip(*batch)
    max_len = max(x.numel() for x in ids)
    input_ids = torch.full((len(ids), max_len), pad_id, dtype=torch.long)
    target = torch.full_like(input_ids, -100)
    mask = torch.zeros_like(input_ids)
    for i, (x, y) in enumerate(zip(ids, labels)):
        input_ids[i, :x.numel()] = x
        target[i, :y.numel()] = y
        mask[i, :x.numel()] = 1
    pixels = torch.cat(pixels, dim=0)
    return input_ids, target, mask, pixels, torch.ones((len(pixels), 1), dtype=torch.long)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--split', default='train')
    p.add_argument('--output', required=True)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--max-tiles', type=int, default=4)
    p.add_argument('--grad-accum', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--lora-r', type=int, default=16)
    p.add_argument('--no-4bit', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument(
        '--perspective',
        choices=tuple(PERSPECTIVE_PROMPTS),
        default='',
        help='Train a LoRA for one perspective prompt. Empty uses the original classifier prompt.',
    )
    args = p.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for InternVL3.5-38B fine-tuning')

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, use_fast=False)
    for option in ("A", "B", "C"):
        option_ids = tokenizer(option, add_special_tokens=False).input_ids
        if len(option_ids) != 1:
            raise RuntimeError(f'{option} must tokenize to one token, got {option_ids}')
        print(f'answer {option}: token_id={option_ids[0]}', flush=True)
    qconfig = None if args.no_4bit else BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=['vision_model', 'pooling_before_gating', 'mlp1'])
    model = AutoModel.from_pretrained(
        args.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
        quantization_config=qconfig, low_cpu_mem_usage=True, device_map={'': 0})
    model.config.use_cache = False
    model.img_context_token_id = tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')
    if args.perspective:
        print(f'Training perspective LoRA: {args.perspective}', flush=True)
    dataset = TwitterDataset(
        args.data, args.split, tokenizer, args.max_tiles, args.limit, args.perspective
    )
    dataset.model_template = model.conv_template
    dataset.num_image_token = model.num_image_token
    dataset.img_context_id = model.img_context_token_id
    if qconfig is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        for name, param in model.named_parameters():
            param.requires_grad = False
    model.gradient_checkpointing_enable()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
        bias='none', target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        modules_to_save=None))
    model.print_trainable_parameters()

    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    loader = DataLoader(dataset, batch_size=1, shuffle=True,
                        collate_fn=lambda batch: collate(batch, pad_id))
    optimizer = torch.optim.AdamW((x for x in model.parameters() if x.requires_grad), lr=args.lr)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = 0
    for epoch in range(args.epochs):
        total = 0.0
        answer_correct = 0
        answer_total = 0
        for idx, (input_ids, labels, mask, pixels, flags) in enumerate(loader, 1):
            device = next(model.parameters()).device
            # Place image tiles with the vision tower; tokens/labels follow the language model device.
            vision = model.get_base_model().vision_model
            vision_device = next(vision.parameters()).device
            pixels = pixels.to(device=vision_device, dtype=torch.bfloat16)
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            mask = mask.to(device)
            flags = flags.to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                outputs = model(pixel_values=pixels, input_ids=input_ids,
                                attention_mask=mask, image_flags=flags, labels=labels)
                raw_loss = outputs.loss
                loss = raw_loss / args.grad_accum
            valid_positions = labels != -100
            target_positions = valid_positions.nonzero(as_tuple=False)
            if target_positions.shape[0] != input_ids.shape[0]:
                raise RuntimeError(f'Expected one target per sample, got {target_positions.tolist()}')
            batch_rows = target_positions[:, 0]
            answer_positions = target_positions[:, 1]
            answer_logits = outputs.logits[batch_rows, answer_positions - 1]
            answer_predictions = answer_logits.argmax(dim=-1)
            answer_targets = labels[batch_rows, answer_positions]
            answer_correct += (answer_predictions == answer_targets).sum().item()
            answer_total += answer_targets.numel()
            if not torch.isfinite(raw_loss):
                raise RuntimeError(f'Non-finite loss at epoch {epoch + 1}, sample {idx}')
            loss.backward()
            total += raw_loss.item()
            if idx % args.grad_accum == 0 or idx == len(loader):
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0:
                    print(f'optimizer_step={step} grad_norm={float(grad_norm):.4f}', flush=True)
            if idx % 20 == 0:
                print(
                    f'epoch={epoch + 1} sample={idx}/{len(loader)} '
                    f'loss={total / idx:.4f} answer_acc={answer_correct / max(answer_total, 1):.4f}',
                    flush=True,
                )
        print(
            f'epoch={epoch + 1} mean_loss={total / max(len(loader), 1):.4f} '
            f'answer_acc={answer_correct / max(answer_total, 1):.4f}',
            flush=True,
        )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    (output / 'training_args.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    print(f'Saved LoRA adapter to {output}', flush=True)


if __name__ == '__main__':
    main()
