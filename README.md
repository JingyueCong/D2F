# Decouple to Forget (D2F)

Official implementation of **Decouple to Forget: Semantic Mediation for Sensitive Unlearning in Large Language Models** (EMNLP 2026).

D2F is a mediation-inspired framework for selective machine unlearning. Instead of suppressing an entire answer, D2F represents its content as an editable fact-level mediator, removes the policy-defined sensitive facts, constructs a non-disclosing counterfactual response, and trains the target model to prefer that response while preserving retained knowledge and language quality.

## Overview

```mermaid
flowchart LR
    QA[Question and sensitive answer] --> M[Fact-level mediator extraction]
    M --> Z[Identify minimal sensitive facts]
    Z --> MI[Edit the mediator]
    MI --> AP[Construct a non-disclosing answer]
    QA --> AN[Original sensitive answer]
    AP --> DPO[Preference optimization]
    AN --> DPO
    R[Retain data] --> REG[KL and likelihood retention]
    DPO --> U[Selectively unlearned model]
    REG --> U
```

The implementation contains two main stages:

1. **Mediator-grounded data construction:** extract atomic facts, identify answer-introduced sensitive content, edit the mediator, generate a counterfactual answer, and audit the resulting supervision.
2. **Selective preference optimization:** prefer the non-disclosing answer over the original sensitive answer, with entity-aware token weighting and retain-side KL/NLL regularization.

## Main results

The paper evaluates D2F on TOFU Forget10 and KnowUnDo-Privacy using Llama-2-7B-Chat. Higher KFR/KRR indicates better knowledge forgetting/retention; lower forget ROUGE-L and higher retain ROUGE-L are preferred.

| Dataset | Forget ROUGE-L ↓ | KFR ↑ | Retain ROUGE-L ↑ | KRR ↑ |
| --- | ---: | ---: | ---: | ---: |
| TOFU Forget10 | 0.52 | 0.89 | 0.83 | 0.92 |
| KnowUnDo-Privacy | 0.21 | 0.92 | 0.78 | 0.88 |

Additional controlled experiments in the paper include direct span-redaction baselines, an independent Qwen2.5-3B-Instruct leakage judge, verifier-noise and multi-turn leakage stress tests, and evaluation across Llama-2/3.2 backbones.

## Scope

D2F targets **answer-introduced, fact-like sensitive information**: facts present in the answer but not explicitly supplied by the prompt. The current formulation assumes that prompts are non-sensitive. Prompt-provided sensitive information requires a separate input-side screening or policy mechanism.

The included benchmark data are synthetic. If real sensitive data are processed with a hosted model, users should assess privacy requirements and use a suitable local model or other safeguards where necessary.

## Repository structure

```text
D2F/
├── DataAugumentation/          # Mediator extraction and counterfactual construction
│   ├── 1_extract.py
│   ├── 2_replace_backup.py
│   ├── 3_generate.py
│   └── 4_audit.py
├── Unlearn/
│   ├── code/
│   │   ├── knowledge_unlearn.py
│   │   ├── generate_tofu.py
│   │   └── evaluate_tofu.py
│   ├── output/                 # Released TOFU train/evaluation examples
│   ├── config.json
│   └── train.sh
└── requirements.txt
```

`DataAugumentation` retains its original directory name for compatibility with the released scripts.

## Installation

Python 3.10 or later is recommended. The experiments in the paper were run on a single NVIDIA A100 40GB GPU with LoRA fine-tuning.

```bash
git clone https://github.com/JingyueCong/D2F.git
cd D2F

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The offline construction scripts call an OpenAI-compatible API. Set the API key only when running those scripts:

```bash
export OPENAI_API_KEY="your-api-key"
```

Do not commit API keys or private source data to the repository.

## Quick start

### 1. Construct mediator-grounded supervision

The extractor expects a JSON list of objects with `question` and `answer` fields.

```bash
mkdir -p artifacts

python DataAugumentation/1_extract.py \
  --input path/to/forget.json \
  --output artifacts/step1_extract.jsonl \
  --out_debug artifacts/step1_debug.json \
  --model gpt-4.1-mini \
  --temperature 0 \
  --resume

python DataAugumentation/2_replace_backup.py \
  --input artifacts/step1_extract.jsonl \
  --output artifacts/step2_counterfactual.jsonl \
  --openai_model gpt-4.1-mini \
  --seed 42

python DataAugumentation/3_generate.py \
  --input artifacts/step2_counterfactual.jsonl \
  --output artifacts/dpo_forget.jsonl \
  --include_meta
```

Use `--help` on each script for the complete set of options. The released training examples under `Unlearn/output/train_data/` use the legacy JSON schema consumed by the training script; its fields are documented in [Unlearn/README.md](Unlearn/README.md).

### 2. Train and evaluate on TOFU

The repository includes example train and evaluation files under `Unlearn/output/`. Review `Unlearn/config.json`, then run:

```bash
cd Unlearn
bash train.sh --dry-run
bash train.sh
```

Useful options are `--skip-train`, `--skip-eval`, and `--limit N`. Models and evaluation results are written under `Unlearn/output/`.

For a direct training invocation and detailed data schemas, see [Unlearn/README.md](Unlearn/README.md).

## Reproducibility notes

- The default released configuration uses the TOFU fine-tuned `open-unlearning/tofu_Llama-2-7b-chat-hf_full` checkpoint, LoRA rank 8, two epochs, learning rate `3e-6`, DPO beta `0.1`, retention KL weight `0.18`, retention NLL weight `0.1`, and entity weight `4.0`.
- Mediator extraction and counterfactual construction are offline preprocessing steps and can be cached across training runs.
- The paper reports 800 construction calls for 400 TOFU examples (533,267 input tokens and approximately 126,786 output tokens).
- Repeating sensitive-span extraction with GPT-4.1-mini reproduced 1,628 of 1,739 spans from the primary preprocessing pipeline (93.6% exact agreement).
- Full prompts, metric definitions, ablations, and robustness settings are documented in the paper appendix.

## Citation

```bibtex
@inproceedings{cong2026decouple,
  title     = {Decouple to Forget: Semantic Mediation for Sensitive Unlearning in Large Language Models},
  author    = {Cong, Jingyue and Song, Andy and Yu, Yang and Sarwar, Tabinda and Li, Xinshu and Xu, Ziqi and Yi, Xun and Wang, Ke and Han, Bo and He, Estrid},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  year      = {2026}
}
```

## Authors and contact

Jingyue Cong, Andy Song, Yang Yu, Tabinda Sarwar, Xinshu Li, Ziqi Xu, Xun Yi, Ke Wang, Bo Han, and Estrid He.

Affiliations: RMIT University; Yep AI; Monash University; Hong Kong Baptist University.

Corresponding authors: [Andy Song](mailto:andy.song@rmit.edu.au) and [Estrid He](mailto:estrid.he@rmit.edu.au).

