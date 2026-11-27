# Cross-Model Representation Distillation (CMRD)

This repository contains the implementation of **Cross-Model Representation Distillation (CMRD)** for low-resource code-mixed toxicity detection.

CMRD leverages a frozen external teacher model (Ex-: BGE-M3) to guide Small Language Model (SLM) representations through cross-model representation alignment during QLoRA fine-tuning. The teacher model and auxiliary alignment components are discarded after training, resulting in an inference model without additional architectural overhead.

The experiments cover two code-mixed language pairs:
- Sinhala–English
- Tamil–English

## Environment

- Python
- `transformers>=5.0`

Install Transformers:

```bash
pip install "transformers>=5.0"
```

Other dependencies can be installed as required by the respective experiment scripts.

## Experimental Components

### 1. Baseline Comparison

Comparison of the proposed method against zero-shot, few-shot, and QLoRA baselines.

### 2. External Model Comparison

Comparison of External encoder models and XLM-R (XLM-RoBERTa).

```bash
python External_Model_Comparison/SLM_External_Encoder_Comparison/BGE/cmrd-gemma.py
```

### 3. Loss Function Ablation

Ablation experiments investigating the contributions of the individual components of the proposed alignment loss functions, using the best-performing configuration.

```bash
python Loss_Function_Ablation/sinhala_cmrd_ablation_bge.py
```

### 4. Proposed Method (CMRD)

Implementation and training of the proposed Cross-Model Representation Distillation framework.

```bash
python Proposed_Method/cmrd_gemma.py
```

## Repository Structure

```text
CMRD/
│
├── baseline_comparison/
│   ├── zero_shot/
│   ├── few_shot/
│   └── qlora_finetuning/
│
├── external_model_comparison/
│   └── SLM External Encoder Comparison/
|   └── XLM-R
│
├── loss_ablation/
│   
│
├── proposed_method/
│   
│
└── README.md
```


## Datasets

We evaluate CMRD on the following two code-mixed toxicity detection datasets:

### 1. Sinhala–English

**Dataset:** [Sinhala-English Code-Mixed and Code-Switched Dataset](https://huggingface.co/datasets/NLPC-UOM/Sinhala-English-Code-Mixed-Code-Switched-Dataset)

- Contains 10,000 annotated comments.
- For our experiments, we use the hate speech annotations.

**Reference:**

Rathnayake, H., et al. (2022). *Adapter-based fine-tuning of pre-trained multilingual language models for code-mixed and code-switched text classification.* Knowledge and Information Systems, 64, 1937–1966.

### 2. Tamil–English

**Dataset:** [DravidianCodeMix Dataset](https://github.com/bharathichezhiyan/DravidianCodeMix-Dataset)

- Contains code-mixed YouTube comments.
- For our experiments, we use the offensive language identification annotations for binary toxicity detection.

**Reference:**

Chakravarthi, B. R., et al. (2022). *DravidianCodeMix: Sentiment Analysis and Offensive Language Identification Dataset for Dravidian Languages in Code-Mixed Text.* Language Resources and Evaluation.


```
