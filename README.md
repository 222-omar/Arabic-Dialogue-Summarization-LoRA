# 🇸🇦 Arabic Dialogue Summarization with LoRA Fine-Tuning

Fine-tune **Google's T5Gemma-2-270M** for Arabic dialogue summarization using **LoRA (Low-Rank Adaptation)** on Google Colab.

<div align="center">

| | Details |
|---|---|
| **Model** | [google/t5gemma-2-270m-270m](https://huggingface.co/google/t5gemma-2-270m-270m) |
| **Dataset** | [mohamedemam/Arabic-samsum-dialogsum](https://huggingface.co/datasets/mohamedemam/Arabic-samsum-dialogsum) (24,813 dialogues) |
| **Method** | LoRA (r=16, α=32) — training only **0.44%** of parameters |
| **Hardware** | Google Colab T4 GPU (free tier) |
| **Training Time** | ~15 minutes |

</div>

## 📋 Overview

This project fine-tunes a Seq2Seq language model for **abstractive summarization of Arabic dialogues**. We use **Parameter-Efficient Fine-Tuning (PEFT)** via LoRA to adapt the model while training only **3.5M out of 786M parameters**.

### Pipeline

```
Arabic Dialogue → T5Gemma Encoder → T5Gemma Decoder → Arabic Summary
                        ↑ LoRA Adapters (q_proj, v_proj)
```

## 🔬 Sample Result

**Input Dialogue:**
<div dir="rtl">

> سامي: `<file_photo>`
> 
> باربرا: أوو هذا حلو جدا
> 
> سامي: 😊
> 
> باربرا: هل ستذهب إلى حفلة لينا الليلة؟
> 
> سامي: نعم
> 
> باربرا: عظيم ، سأراك هناك 😊
> 
> سامي: أراك 😘

</div>

| | Summary |
|---|---|
| ✅ **Human** | ستجتمع باربرا وسامي في حفلة لينا الليلة. |
| 🎯 **PEFT Model** | سيتوجه باربرا إلى حفلة لينا. يعتقد سامي أنها جميلة جدا. |

## 🏗️ Architecture

- **Base Model**: T5Gemma-2-270M — a Seq2Seq (encoder-decoder) model based on Google's Gemma architecture
- **Fine-Tuning**: LoRA applied to `q_proj` and `v_proj` attention layers
- **Task Type**: `SEQ_2_SEQ_LM`

### Training Configuration

| Parameter | Value |
|---|---|
| LoRA Rank (r) | 16 |
| LoRA Alpha | 32 |
| Learning Rate | 1e-3 |
| Epochs | 3 |
| Batch Size | 2 (× 4 gradient accumulation) |
| Optimizer | AdamW |
| Scheduler | Cosine |
| Precision | FP16 |

### Training Results

| Epoch | Training Loss | Validation Loss |
|-------|--------------|----------------|
| 1 | 1.777 | 2.099 |
| 2 | 1.304 | 1.331 |
| 3 | 1.159 | 1.238 |

## 🚀 Quick Start

### Run on Google Colab

1. Upload `Arabic_Dialogue_Summarization_LoRA_Gemma.ipynb` to [Google Colab](https://colab.research.google.com/)
2. Set runtime to **T4 GPU** (`Runtime → Change runtime type → T4 GPU`)
3. Accept the [T5Gemma license](https://huggingface.co/google/t5gemma-2-270m-270m) on Hugging Face
4. Run all cells sequentially

### Requirements

```
transformers>=4.44.0
datasets
accelerate>=0.26.0
peft>=0.12.0
bitsandbytes>=0.43.0
evaluate
rouge_score
huggingface_hub
```

## 📁 Project Structure

```
├── Arabic_Dialogue_Summarization_LoRA_Gemma.ipynb   # Main notebook
├── Lab_2_fine_tune_generative_ai_model.ipynb         # Reference notebook (FLAN-T5)
└── README.md
```

## 📚 References

- [T5Gemma Paper](https://huggingface.co/google/t5gemma-2-270m-270m)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [PEFT Library](https://github.com/huggingface/peft)
- [Arabic-samsum-dialogsum Dataset](https://huggingface.co/datasets/mohamedemam/Arabic-samsum-dialogsum)
