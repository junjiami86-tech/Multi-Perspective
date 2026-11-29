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
bash run_twitter2015_perspective_loras.sh
```

### Data

We provide the following datasets used in our experiments:

- Evaluation benchmarks:
  - [Twitter-2015](https://www.kaggle.com/datasets/mocmeo/data-twitter-2015-2017): The Twitter-2015 dataset consists of 5,338 image-text pairs collected from Twitter between 2014 and 2015. Each sample contains a tweet, its associated image, and aspect-level sentiment annotations. The dataset covers three sentiment polarities: positive, neutral, and negative, and is widely used to evaluate multimodal aspect-based sentiment analysis (MABSA) models.
  - [Twitter-2017](https://www.kaggle.com/datasets/mocmeo/data-twitter-2015-2017): The Twitter-2017 dataset consists of 5,972 image-text pairs collected from Twitter between 2016 and 2017. Similar to Twitter-2015, each sample provides textual and visual information with aspect-level sentiment annotations across three sentiment categories: positive, neutral, and negative. It serves as another widely adopted benchmark for evaluating MABSA methods.
  - [MSED](https://github.com/MSEDdataset/MSED): The MSED dataset contains 9,190 text-image pairs collected from various social media platforms and image-sharing websites, including Twitter, Getty Images, and Flickr. It provides fine-grained annotations for three sentiment classes, six emotion classes, and six desire classes, supporting multi-modal sentiment, emotion, and desire recognition.

```text
data/twitter2015/
  absa/train.txt
  absa/dev.txt
  absa/test.txt
  images/*.jpg
```

### Model

We provide the following models used in our experiments:

- Models:
  - [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct): The Qwen2.5-VL model, developed by the Qwen team, is a family of multimodal large language models available in 3B, 7B, and 72B parameter sizes. It demonstrates strong capabilities in visual perception, image understanding, video analysis, and visual reasoning, making it suitable for various vision-language tasks. 
  - [InternVL3.5-38B-Flash](https://huggingface.co/OpenGVLab/InternVL3_5-38B-Flash): The InternVL3.5-38B-Flash model, developed by the OpenGVLab team, is a 38.4-billion-parameter multimodal large language model. It integrates vision and language capabilities and employs a cascade reinforcement learning framework to enhance reasoning performance and inference efficiency across various multimodal tasks.

Please cite the paper and star this repo if you use MCPR and find it helpful. Feel free to contact mijunjia@hunnu.edu.cn or open an issue if you have any questions.
