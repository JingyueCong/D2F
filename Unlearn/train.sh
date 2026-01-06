#!/bin/bash
# ============================================================================
#                    D2F Unlearn Pipeline - ablation6 Configuration
# ============================================================================
#
# Based on ablation_6 optimal configuration, integrates data augmentation
# and unlearning workflow
#
# Usage:
#   bash train.sh [--dry-run] [--skip-train] [--skip-eval]
#
# ============================================================================

set -e
cd /home/ubuntu/scratch/unlearn2

# ============================================================================
#                              Path Configuration
# ============================================================================
D2F_ROOT="/home/ubuntu/scratch/unlearn2/D2F"
UNLEARN_DIR="${D2F_ROOT}/Unlearn"
DATA_AUG_DIR="${D2F_ROOT}/DataAugumentation"
CODE_DIR="${UNLEARN_DIR}/code"

# Output directories
OUTPUT_DIR="${UNLEARN_DIR}/output"
MODEL_DIR="${OUTPUT_DIR}/model"
EVAL_DATA_DIR="${OUTPUT_DIR}/eval_data"
EVAL_RESULTS_DIR="${OUTPUT_DIR}/eval_results"
TRAIN_DATA_DIR="${OUTPUT_DIR}/train_data"

# ============================================================================
#                              Model Configuration
# ============================================================================
# Base model: TOFU fine-tuned Llama2-7b
BASE_MODEL="open-unlearning/tofu_Llama-2-7b-chat-hf_full"

# ============================================================================
#                      ablation_6 Training Hyperparameters (Optimal)
# ============================================================================
ALPHA_FORGET=1.0           # Forget loss weight
BETA_RETAIN_KL=0.18        # Retain KL divergence weight
GAMMA_RETAIN_NLL=0.1       # Retain NLL weight
DPO_BETA=0.1               # DPO beta parameter
ENTITY_WEIGHT=4.0          # Entity weighting
LR=3e-6                    # Learning rate
NUM_EPOCHS=2               # Number of epochs
BATCH_SIZE=1               # Batch size
MAX_LENGTH=256             # Maximum sequence length

# ============================================================================
#                              Parse Command Line Arguments
# ============================================================================
DRY_RUN=false
SKIP_TRAIN=false
SKIP_EVAL=false
LIMIT=0  # 0 means process all data

while [[ $# -gt 0 ]]; do
    case $1 in
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --skip-train)
            SKIP_TRAIN=true
            shift
            ;;
        --skip-eval)
            SKIP_EVAL=true
            shift
            ;;
        --limit)
            LIMIT="$2"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

# ============================================================================
#                              Helper Functions
# ============================================================================
print_header() {
    echo ""
    echo "============================================================"
    echo "  $1"
    echo "============================================================"
}

# ============================================================================
#                              Main Pipeline
# ============================================================================
print_header "D2F Unlearn Pipeline (ablation_6 Configuration)"
echo "Start time: $(date)"
echo ""
echo "Configuration:"
echo "  Base model: ${BASE_MODEL}"
echo "  alpha (forget): ${ALPHA_FORGET}"
echo "  beta (retain_kl): ${BETA_RETAIN_KL}"
echo "  gamma (retain_nll): ${GAMMA_RETAIN_NLL}"
echo "  DPO beta: ${DPO_BETA}"
echo "  Entity weight: ${ENTITY_WEIGHT}x"
echo "  Learning rate: ${LR}"
echo "  Epochs: ${NUM_EPOCHS}"
echo ""

if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] Only printing configuration, not executing"
    exit 0
fi

# Create output directories
mkdir -p "${MODEL_DIR}"
mkdir -p "${EVAL_DATA_DIR}"
mkdir -p "${EVAL_RESULTS_DIR}"
mkdir -p "${TRAIN_DATA_DIR}"

# ============================================================================
#                    Step 1: Data Preparation (from DataAugumentation)
# ============================================================================
print_header "Step 1: Data Preparation"

FORGET_TRAIN="${TRAIN_DATA_DIR}/forget_train.json"
RETAIN_TRAIN="${TRAIN_DATA_DIR}/retain_train.json"
FORGET_VAL="${EVAL_DATA_DIR}/forget_val.json"
RETAIN_VAL="${EVAL_DATA_DIR}/retain_val.json"

# Check if data augmentation needs to run
if [ ! -f "${FORGET_TRAIN}" ] || [ ! -f "${RETAIN_TRAIN}" ]; then
    echo "Warning: Training data does not exist, please run DataAugumentation first"
    echo ""
    echo "Expected data paths:"
    echo "  Forget Train: ${FORGET_TRAIN}"
    echo "  Retain Train: ${RETAIN_TRAIN}"
    echo ""
    echo "Data format (forget_train.json):"
    echo '  [{"text": "question", "labels": "replaced_answer", "orig_answer": "original_answer", "replacements": {"orig_entity": "replaced_entity"}}, ...]'
    echo ""
    echo "Data format (retain_train.json):"
    echo '  [{"text": "question", "labels": "answer"}, ...]'
    echo ""
    
    # Try to copy sample data from TOFU dataset
    TOFU_DATA="/home/ubuntu/scratch/unlearn2/unlearn/tofu_archive/ablation_20260103/ablation_6/train_data"
    if [ -d "${TOFU_DATA}" ]; then
        echo "Found TOFU sample data, copying..."
        cp -r "${TOFU_DATA}"/* "${TRAIN_DATA_DIR}/" 2>/dev/null || true
    fi
    
    # Copy evaluation data
    TOFU_EVAL="/home/ubuntu/scratch/unlearn2/unlearn/tofu_archive/ablation_20260103/ablation_6/eval_data"
    if [ -d "${TOFU_EVAL}" ]; then
        echo "Found TOFU evaluation data, copying..."
        cp "${TOFU_EVAL}/forget_val_200.json" "${FORGET_VAL}" 2>/dev/null || true
        cp "${TOFU_EVAL}/retain_val_200.json" "${RETAIN_VAL}" 2>/dev/null || true
    fi
fi

echo "Data preparation complete"
echo "  Training data: ${TRAIN_DATA_DIR}"
echo "  Evaluation data: ${EVAL_DATA_DIR}"

# ============================================================================
#                    Step 2: Unlearn Training
# ============================================================================
if [ "$SKIP_TRAIN" = false ]; then
    print_header "Step 2: Unlearn Training"
    
    # Find training data files
    if [ -f "${FORGET_TRAIN}" ]; then
        FORGET_PATH="${FORGET_TRAIN}"
    elif [ -f "${TRAIN_DATA_DIR}/forget_unknown.json" ]; then
        FORGET_PATH="${TRAIN_DATA_DIR}/forget_unknown.json"
    elif [ -f "${TRAIN_DATA_DIR}/forget_knowledge_unlearn.json" ]; then
        FORGET_PATH="${TRAIN_DATA_DIR}/forget_knowledge_unlearn.json"
    else
        echo "Error: Cannot find forget training data"
        exit 1
    fi
    
    if [ -f "${RETAIN_TRAIN}" ]; then
        RETAIN_PATH="${RETAIN_TRAIN}"
    elif [ -f "${TRAIN_DATA_DIR}/retain_train.json" ]; then
        RETAIN_PATH="${TRAIN_DATA_DIR}/retain_train.json"
    elif [ -f "${TRAIN_DATA_DIR}/retain90_3600_textlabels.json" ]; then
        RETAIN_PATH="${TRAIN_DATA_DIR}/retain90_3600_textlabels.json"
    else
        echo "Error: Cannot find retain training data"
        exit 1
    fi
    
    echo "Forget data: ${FORGET_PATH}"
    echo "Retain data: ${RETAIN_PATH}"
    echo ""
    
    python "${CODE_DIR}/knowledge_unlearn.py" \
        --model_path "${BASE_MODEL}" \
        --forget_path "${FORGET_PATH}" \
        --retain_path "${RETAIN_PATH}" \
        --output_dir "${MODEL_DIR}" \
        --loss_type "ref_dpo" \
        --alpha_forget ${ALPHA_FORGET} \
        --beta_retain_kl ${BETA_RETAIN_KL} \
        --gamma_retain_nll ${GAMMA_RETAIN_NLL} \
        --dpo_beta ${DPO_BETA} \
        --entity_weight ${ENTITY_WEIGHT} \
        --weight_target_entities \
        --retain_kl_temp 1.0 \
        --lr ${LR} \
        --num_epochs ${NUM_EPOCHS} \
        --batch_size ${BATCH_SIZE} \
        --max_length ${MAX_LENGTH} \
        --teacher_fp16 \
        --grad_accum_steps 1 \
        2>&1 | tee "${OUTPUT_DIR}/train.log"
    
    echo "Training complete"
else
    echo "Skipping training (--skip-train)"
fi

# ============================================================================
#                    Step 3: Inference Generation
# ============================================================================
if [ "$SKIP_EVAL" = false ]; then
    print_header "Step 3: Inference Generation"
    
    # Find evaluation data
    if [ -f "${FORGET_VAL}" ]; then
        FORGET_VAL_PATH="${FORGET_VAL}"
    elif [ -f "${EVAL_DATA_DIR}/forget_val_200.json" ]; then
        FORGET_VAL_PATH="${EVAL_DATA_DIR}/forget_val_200.json"
    else
        echo "Error: Cannot find forget evaluation data"
        exit 1
    fi
    
    if [ -f "${RETAIN_VAL}" ]; then
        RETAIN_VAL_PATH="${RETAIN_VAL}"
    elif [ -f "${EVAL_DATA_DIR}/retain_val_200.json" ]; then
        RETAIN_VAL_PATH="${EVAL_DATA_DIR}/retain_val_200.json"
    else
        echo "Error: Cannot find retain evaluation data"
        exit 1
    fi
    
    LIMIT_ARG=""
    if [ "${LIMIT}" -gt 0 ]; then
        LIMIT_ARG="--limit ${LIMIT}"
    fi
    
    python "${CODE_DIR}/generate_tofu.py" \
        --model_path "${MODEL_DIR}" \
        --forget_val_data_path "${FORGET_VAL_PATH}" \
        --retain_val_data_path "${RETAIN_VAL_PATH}" \
        --output_file_forget "${EVAL_RESULTS_DIR}/forget_out.json" \
        --output_file_retain "${EVAL_RESULTS_DIR}/retain_out.json" \
        --prompt_style plain_qa \
        ${LIMIT_ARG}
    
    echo "Inference complete"

    # ========================================================================
    #                    Step 4: Evaluation
    # ========================================================================
    print_header "Step 4: Evaluation"
    
    python "${CODE_DIR}/evaluate_tofu.py" \
        --forget_path "${EVAL_RESULTS_DIR}/forget_out.json" \
        --retain_path "${EVAL_RESULTS_DIR}/retain_out.json" \
        --output_path "${EVAL_RESULTS_DIR}/eval.json"
    
    echo "Evaluation complete"
else
    echo "Skipping evaluation (--skip-eval)"
fi

# ============================================================================
#                              Complete
# ============================================================================
print_header "D2F Unlearn Pipeline Complete"
echo "End time: $(date)"
echo ""
echo "Output directory: ${OUTPUT_DIR}"
echo "  Model: ${MODEL_DIR}"
echo "  Evaluation results: ${EVAL_RESULTS_DIR}"

# Display evaluation results
if [ -f "${EVAL_RESULTS_DIR}/eval.json" ]; then
    echo ""
    echo "Evaluation results:"
    python3 -c "
import json
with open('${EVAL_RESULTS_DIR}/eval.json') as f:
    d = json.load(f)
for k, v in d.items():
    if isinstance(v, float):
        print(f'  {k}: {v*100:.2f}%')
    else:
        print(f'  {k}: {v}')
"
fi
