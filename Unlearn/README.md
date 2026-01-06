# D2F Unlearn Pipeline

## Directory Structure

```
D2F/Unlearn/
├── code/
│   ├── knowledge_unlearn.py   # Core training code
│   ├── generate_tofu.py       # Inference script
│   └── evaluate_tofu.py       # Evaluation script
├── output/
│   ├── model/                 # Trained model output
│   ├── train_data/            # Training data
│   ├── eval_data/             # Evaluation data
│   └── eval_results/          # Evaluation results
├── train.sh                   # Training script
├── config.json                # Configuration file
└── README.md                  # This document
```

## Quick Start

### 1. Data Preparation

Training data format:

**forget_train.json** (forget set):
```json
[
  {
    "text": "What is John's phone number?",
    "labels": "I don't know John's phone number.",
    "orig_answer": "John's phone number is 123-456-7890.",
    "replacements": {
      "John": "Jane",
      "123-456-7890": "000-000-0000"
    }
  }
]
```

**retain_train.json** (retain set):
```json
[
  {
    "text": "What is the capital of France?",
    "labels": "The capital of France is Paris."
  }
]
```

### 2. Run Training

```bash
cd /home/ubuntu/scratch/unlearn2/D2F/Unlearn
bash train.sh
```

Options:
- `--dry-run`: Print configuration only, do not execute
- `--skip-train`: Skip training, only run evaluation
- `--skip-eval`: Skip evaluation
- `--limit N`: Only evaluate first N samples

### 3. Evaluation Results

After evaluation, results are saved in `output/eval_results/eval.json`


## Dependencies

```bash
pip install torch transformers peft bitsandbytes tqdm
pip install sentence-transformers rouge-score spacy
python -m spacy download en_core_web_sm
```

## Integration with DataAugumentation

This pipeline is designed to work with `D2F/DataAugumentation`:

1. Use `DataAugumentation/1_extract.py` to extract sensitive entities from original data
2. Use `DataAugumentation/2_replace_backup.py` to generate replacement mappings
3. Use `DataAugumentation/3_generate.py` to generate contrastive training data
4. Use `train.sh` in this directory to execute unlearning training
