# D2F unlearning pipeline

This directory contains the selective preference-optimization, generation, and TOFU evaluation code used by D2F.

## Directory structure

```text
Unlearn/
├── code/
│   ├── knowledge_unlearn.py   # D2F training objective
│   ├── generate_tofu.py       # Forget/retain generation
│   └── evaluate_tofu.py       # Automatic evaluation
├── output/
│   ├── model/                 # LoRA adapter and checkpoints (generated)
│   ├── train_data/            # Released training examples
│   ├── eval_data/             # Released evaluation examples
│   └── eval_results/          # Generated predictions and metrics
├── config.json
└── train.sh
```

## Data format

The training code currently consumes JSON lists in the following legacy schema.

Forget set:

```json
[
  {
    "text": "Question text",
    "labels": "Mediator-grounded non-disclosing answer",
    "orig_answer": "Original answer containing the target fact",
    "replacements": {
      "sensitive span": "safe counterfactual span"
    }
  }
]
```

Retain set:

```json
[
  {
    "text": "Question text",
    "labels": "Reference answer to preserve"
  }
]
```

The `replacements` keys identify sensitive spans in the rejected answer. When entity-aware token weighting is enabled, these spans receive the configured preference weight.

## Run the released configuration

From this directory:

```bash
bash train.sh --dry-run
bash train.sh
```

Available controls:

- `--dry-run`: print the configuration without training or evaluation.
- `--skip-train`: reuse an existing model and run generation/evaluation only.
- `--skip-eval`: train without running generation/evaluation.
- `--limit N`: evaluate only the first `N` forget and retain samples.

The script resolves paths relative to the repository, so no machine-specific path edits are required.

## Direct training invocation

```bash
python code/knowledge_unlearn.py \
  --model_path open-unlearning/tofu_Llama-2-7b-chat-hf_full \
  --forget_path output/train_data/forget_train.json \
  --retain_path output/train_data/retain_train.json \
  --output_dir output/model \
  --loss_type ref_dpo \
  --alpha_forget 1.0 \
  --beta_retain_kl 0.18 \
  --gamma_retain_nll 0.1 \
  --dpo_beta 0.1 \
  --entity_weight 4.0 \
  --weight_target_entities \
  --lr 3e-6 \
  --num_epochs 2 \
  --batch_size 1 \
  --max_length 256 \
  --lora_r 8 \
  --lora_alpha 16 \
  --teacher_fp16
```

## Outputs

- Final LoRA adapter and tokenizer: `output/model/`
- Per-epoch checkpoints: `output/model/checkpoint-epoch*/`
- Forget/retain generations: `output/eval_results/forget_out.json` and `retain_out.json`
- Evaluation summary: `output/eval_results/eval.json`

Install the dependencies from the repository root before running this pipeline:

```bash
pip install -r ../requirements.txt
python -m spacy download en_core_web_sm
```
