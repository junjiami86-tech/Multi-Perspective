#!/usr/bin/env bash
set -euo pipefail

# Train one LoRA for each perspective on the Twitter2015 training labels,
# then generate the three perspective views and their generative projection.
# The dataset has polarity labels but no gold quote spans, so each adapter
# supervises only the gold A/B/C option under its own perspective prompt.
#
# Override these when the model or interpreter is not on the default path:
#   MODEL=/path/to/InternVL3_5-38B-Flash PYTHON=python bash run_twitter2015_perspective_loras.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
MODEL="${MODEL:-OpenGVLab/InternVL3_5-38B-Flash}"
DATA="${DATA:-$ROOT/data/twitter2015}"
OUTPUT="${OUTPUT:-$ROOT/outputs/twitter2015_aspect_internvl35_38b_retrain}"
ADAPTER="$OUTPUT/lora_adapter"
PERSPECTIVE_ADAPTERS="psychologist=$OUTPUT/lora_psychologist,experiencer=$OUTPUT/lora_experiencer,bystander=$OUTPUT/lora_bystander"
RAW="$OUTPUT/predictions_generative_projection_raw.jsonl"
ADAPTER_ARGS=()

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

for name in psychologist experiencer bystander; do
  ADAPTER_DIR="$OUTPUT/lora_${name}"
  if [[ -f "$ADAPTER_DIR/adapter_config.json" ]]; then
    echo "Skip existing ${name} adapter: $ADAPTER_DIR"
    continue
  fi
  echo "Train ${name} LoRA..."
  "$PYTHON" -u "$ROOT/train_twitter2015_expression.py" \
    --model "$MODEL" \
    --data "$DATA" \
    --split train \
    --perspective "$name" \
    --output "$ADAPTER_DIR" \
    --epochs 2 \
    --max-tiles 4 \
    --grad-accum 8
done

echo "Completed perspective adapters under $OUTPUT"

for name in psychologist experiencer bystander; do
  if [[ ! -f "$OUTPUT/lora_${name}/adapter_config.json" ]]; then
    echo "Missing ${name} LoRA under $OUTPUT" >&2
    exit 1
  fi
done

if [[ -f "$ADAPTER/adapter_config.json" ]]; then
  ADAPTER_ARGS=(--adapter "$ADAPTER")
else
  echo "No single LoRA at $ADAPTER; single view and projection use the base model."
fi

echo "Generate three perspective-specific LoRA views and their generative projection..."
"$PYTHON" -u "$ROOT/twitter2015_expression.py" \
  --model "$MODEL" \
  --data "$DATA" \
  "${ADAPTER_ARGS[@]}" \
  --perspective-adapters "$PERSPECTIVE_ADAPTERS" \
  --out "$RAW" \
  --splits train,dev,test \
  --batch-size 2 \
  --max-new-tokens 128 \
  --max-tiles 4 \
  --decision projection

echo "Completed. Predictions: $RAW"
