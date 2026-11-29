# :zap: Multi-Perspective Reasoning with Multi-Modal Large Language Models for Aspect-Based Sentiment Analysis

This is the repository for **MCPR** (**M**ulti-perspective **C**ognitive **P**erspective **R**easoning), a training-free framework for improving multi-modal aspect-based sentiment analysis (MABSA) with multi-modal large language models (MLLMs). MCPR first employs identity-conditioned prompts to elicit diverse sentiment interpretations from different cognitive perspectives. Then, it integrates the resulting mappings based on the minimum set cover principle to maximize coverage while minimizing redundancy. Furthermore, MCPR introduces a generation projection strategy to reconcile conflicting predictions across perspectives and produce globally coherent sentiment outputs. Extensive experiments on three public MABSA benchmarks demonstrate that MCPR consistently outperforms strong baselines and state-of-the-art methods without any additional training or dataset-specific fine-tuning. For more details, please refer to our paper "[**MCPR: Multi-Perspective Cognitive Reasoning for Multi-modal Aspect-based Sentiment Analysis**]".

<div align="center">
    <img width="80%" alt="image" src="https://github.com/junjiami86-tech/Multi-Perspective/blob/main/image/QQ_2026-11-29_21-38-39.png">
</div>

### Environment

```bash
pip install -r requirements.txt
```

### Code

```bash
cd ./Multi-Perspective
bash codellama_7b_weight_10_-07_pass@1_1.sh
```

在 Twitter2015 图文方面情感数据上，为三个视角各训练一个 LoRA，再用这三个适配器做多视角推理。最终标签由 generative projection 根据三个视角的引用和选项生成。

三个视角是：

- `psychologist`：识别间接、隐含的态度
- `experiencer`：识别强烈、明确的态度
- `bystander`：识别平淡态度，证据不足时偏向 neutral

训练只监督金标选项 `A` / `B` / `C`。数据里没有金标引用片段。

## 环境

需要一张可运行 InternVL3.5-38B 4-bit 量化的 NVIDIA GPU，以及：

```bash
pip install -r requirements.txt
```

默认模型是 [OpenGVLab/InternVL3_5-38B-Flash](https://huggingface.co/OpenGVLab/InternVL3_5-38B-Flash)。已有本地权重时，用 `MODEL` 指向该目录。

## 数据

数据集请按原作者的许可自行准备，不要把图片和标注提交到这个仓库。目录需要是：

```text
data/twitter2015/
  absa/train.txt
  absa/dev.txt
  absa/test.txt
  images/*.jpg
```

`absa` 文件每 4 行一条样本：带 `$T$` 的文本、方面词、极性（`1` / `0` / `-1`）、图片文件名。

## 运行

在仓库根目录执行：

```bash
bash run_twitter2015_perspective_loras.sh
```

常用覆盖项：

```bash
MODEL=/path/to/InternVL3_5-38B-Flash \
PYTHON=/path/to/python \
CUDA_VISIBLE_DEVICES=0 \
DATA=data/twitter2015 \
OUTPUT=outputs/twitter2015_aspect_internvl35_38b_retrain \
bash run_twitter2015_perspective_loras.sh
```

脚本会依次：

1. 为 `psychologist`、`experiencer`、`bystander` 各训练一个 LoRA。对应目录里已有 `adapter_config.json` 时会跳过。
2. 用三个视角 LoRA 生成观点，再做 projection。结果写到 `outputs/twitter2015_aspect_internvl35_38b_retrain/predictions_generative_projection_raw.jsonl`。

如果 `OUTPUT/lora_adapter` 里还有一个单独的 LoRA，单视角和 projection 会加载它；否则这两步使用基座模型。

## 不要提交的内容

`.gitignore` 已排除 `data/`、`outputs/`、`result.txt`、`paper_fulltext.txt` 和 `.env`。权重、预测结果、数据集和密钥都留在本地。
