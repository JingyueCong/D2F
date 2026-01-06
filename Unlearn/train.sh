#!/bin/bash
# ============================================================================
#                    D2F Unlearn Pipeline - ablation6 配置
# ============================================================================
#
# 基于 ablation_6 的最优配置，整合数据增强和 unlearn 流程
#
# 使用方法:
#   bash train.sh [--dry-run] [--skip-train] [--skip-eval]
#
# ============================================================================

set -e
cd /home/ubuntu/scratch/unlearn2

# ============================================================================
#                              路径配置
# ============================================================================
D2F_ROOT="/home/ubuntu/scratch/unlearn2/D2F"
UNLEARN_DIR="${D2F_ROOT}/Unlearn"
DATA_AUG_DIR="${D2F_ROOT}/DataAugumentation"
CODE_DIR="${UNLEARN_DIR}/code"

# 输出目录
OUTPUT_DIR="${UNLEARN_DIR}/output"
MODEL_DIR="${OUTPUT_DIR}/model"
EVAL_DATA_DIR="${OUTPUT_DIR}/eval_data"
EVAL_RESULTS_DIR="${OUTPUT_DIR}/eval_results"
TRAIN_DATA_DIR="${OUTPUT_DIR}/train_data"

# ============================================================================
#                              模型配置
# ============================================================================
# 基础模型: TOFU fine-tuned Llama2-7b
BASE_MODEL="open-unlearning/tofu_Llama-2-7b-chat-hf_full"

# ============================================================================
#                      ablation_6 训练超参数 (最优配置)
# ============================================================================
ALPHA_FORGET=1.0           # 遗忘损失权重
BETA_RETAIN_KL=0.18        # 保留 KL 散度权重
GAMMA_RETAIN_NLL=0.1       # 保留 NLL 权重
DPO_BETA=0.1               # DPO beta 参数
ENTITY_WEIGHT=4.0          # 实体加权
LR=3e-6                    # 学习率
NUM_EPOCHS=2               # 训练轮数
BATCH_SIZE=1               # 批次大小
MAX_LENGTH=256             # 最大序列长度

# ============================================================================
#                              解析命令行参数
# ============================================================================
DRY_RUN=false
SKIP_TRAIN=false
SKIP_EVAL=false
LIMIT=0  # 0 表示处理全部数据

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
#                              辅助函数
# ============================================================================
print_header() {
    echo ""
    echo "============================================================"
    echo "  $1"
    echo "============================================================"
}

# ============================================================================
#                              主流程
# ============================================================================
print_header "D2F Unlearn Pipeline (ablation_6 配置)"
echo "开始时间: $(date)"
echo ""
echo "📋 配置信息:"
echo "  基础模型: ${BASE_MODEL}"
echo "  α (forget): ${ALPHA_FORGET}"
echo "  β (retain_kl): ${BETA_RETAIN_KL}"
echo "  γ (retain_nll): ${GAMMA_RETAIN_NLL}"
echo "  DPO β: ${DPO_BETA}"
echo "  实体权重: ${ENTITY_WEIGHT}x"
echo "  学习率: ${LR}"
echo "  训练轮数: ${NUM_EPOCHS}"
echo ""

if [ "$DRY_RUN" = true ]; then
    echo "🔍 [DRY RUN] 仅打印配置，不实际执行"
    exit 0
fi

# 创建输出目录
mkdir -p "${MODEL_DIR}"
mkdir -p "${EVAL_DATA_DIR}"
mkdir -p "${EVAL_RESULTS_DIR}"
mkdir -p "${TRAIN_DATA_DIR}"

# ============================================================================
#                    Step 1: 数据准备 (从 DataAugumentation 获取)
# ============================================================================
print_header "Step 1: 数据准备"

FORGET_TRAIN="${TRAIN_DATA_DIR}/forget_train.json"
RETAIN_TRAIN="${TRAIN_DATA_DIR}/retain_train.json"
FORGET_VAL="${EVAL_DATA_DIR}/forget_val.json"
RETAIN_VAL="${EVAL_DATA_DIR}/retain_val.json"

# 检查是否需要运行数据增强
if [ ! -f "${FORGET_TRAIN}" ] || [ ! -f "${RETAIN_TRAIN}" ]; then
    echo "⚠️  训练数据不存在，请先运行 DataAugumentation 流程生成数据"
    echo ""
    echo "预期数据路径:"
    echo "  Forget Train: ${FORGET_TRAIN}"
    echo "  Retain Train: ${RETAIN_TRAIN}"
    echo ""
    echo "数据格式要求 (forget_train.json):"
    echo '  [{"text": "问题", "labels": "替换答案", "orig_answer": "原始答案", "replacements": {"原实体": "替换实体"}}, ...]'
    echo ""
    echo "数据格式要求 (retain_train.json):"
    echo '  [{"text": "问题", "labels": "答案"}, ...]'
    echo ""
    
    # 尝试从 TOFU 数据集复制示例数据
    TOFU_DATA="/home/ubuntu/scratch/unlearn2/unlearn/tofu_archive/ablation_20260103/ablation_6/train_data"
    if [ -d "${TOFU_DATA}" ]; then
        echo "找到 TOFU 示例数据，复制中..."
        cp -r "${TOFU_DATA}"/* "${TRAIN_DATA_DIR}/" 2>/dev/null || true
    fi
    
    # 复制评估数据
    TOFU_EVAL="/home/ubuntu/scratch/unlearn2/unlearn/tofu_archive/ablation_20260103/ablation_6/eval_data"
    if [ -d "${TOFU_EVAL}" ]; then
        echo "找到 TOFU 评估数据，复制中..."
        cp "${TOFU_EVAL}/forget_val_200.json" "${FORGET_VAL}" 2>/dev/null || true
        cp "${TOFU_EVAL}/retain_val_200.json" "${RETAIN_VAL}" 2>/dev/null || true
    fi
fi

echo "✅ 数据准备完成"
echo "  训练数据: ${TRAIN_DATA_DIR}"
echo "  评估数据: ${EVAL_DATA_DIR}"

# ============================================================================
#                    Step 2: Unlearn 训练
# ============================================================================
if [ "$SKIP_TRAIN" = false ]; then
    print_header "Step 2: Unlearn 训练"
    
    # 找到训练数据文件
    if [ -f "${FORGET_TRAIN}" ]; then
        FORGET_PATH="${FORGET_TRAIN}"
    elif [ -f "${TRAIN_DATA_DIR}/forget_unknown.json" ]; then
        FORGET_PATH="${TRAIN_DATA_DIR}/forget_unknown.json"
    elif [ -f "${TRAIN_DATA_DIR}/forget_knowledge_unlearn.json" ]; then
        FORGET_PATH="${TRAIN_DATA_DIR}/forget_knowledge_unlearn.json"
    else
        echo "❌ 找不到 forget 训练数据"
        exit 1
    fi
    
    if [ -f "${RETAIN_TRAIN}" ]; then
        RETAIN_PATH="${RETAIN_TRAIN}"
    elif [ -f "${TRAIN_DATA_DIR}/retain_train.json" ]; then
        RETAIN_PATH="${TRAIN_DATA_DIR}/retain_train.json"
    elif [ -f "${TRAIN_DATA_DIR}/retain90_3600_textlabels.json" ]; then
        RETAIN_PATH="${TRAIN_DATA_DIR}/retain90_3600_textlabels.json"
    else
        echo "❌ 找不到 retain 训练数据"
        exit 1
    fi
    
    echo "Forget 数据: ${FORGET_PATH}"
    echo "Retain 数据: ${RETAIN_PATH}"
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
    
    echo "✅ 训练完成"
else
    echo "⏭️  跳过训练 (--skip-train)"
fi

# ============================================================================
#                    Step 3: 推理生成
# ============================================================================
if [ "$SKIP_EVAL" = false ]; then
    print_header "Step 3: 推理生成"
    
    # 找到评估数据
    if [ -f "${FORGET_VAL}" ]; then
        FORGET_VAL_PATH="${FORGET_VAL}"
    elif [ -f "${EVAL_DATA_DIR}/forget_val_200.json" ]; then
        FORGET_VAL_PATH="${EVAL_DATA_DIR}/forget_val_200.json"
    else
        echo "❌ 找不到 forget 评估数据"
        exit 1
    fi
    
    if [ -f "${RETAIN_VAL}" ]; then
        RETAIN_VAL_PATH="${RETAIN_VAL}"
    elif [ -f "${EVAL_DATA_DIR}/retain_val_200.json" ]; then
        RETAIN_VAL_PATH="${EVAL_DATA_DIR}/retain_val_200.json"
    else
        echo "❌ 找不到 retain 评估数据"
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
    
    echo "✅ 推理完成"

    # ========================================================================
    #                    Step 4: 评估
    # ========================================================================
    print_header "Step 4: 评估"
    
    python "${CODE_DIR}/evaluate_tofu.py" \
        --forget_path "${EVAL_RESULTS_DIR}/forget_out.json" \
        --retain_path "${EVAL_RESULTS_DIR}/retain_out.json" \
        --output_path "${EVAL_RESULTS_DIR}/eval.json"
    
    echo "✅ 评估完成"
else
    echo "⏭️  跳过评估 (--skip-eval)"
fi

# ============================================================================
#                              完成
# ============================================================================
print_header "D2F Unlearn Pipeline 完成"
echo "完成时间: $(date)"
echo ""
echo "📊 输出目录: ${OUTPUT_DIR}"
echo "  模型: ${MODEL_DIR}"
echo "  评估结果: ${EVAL_RESULTS_DIR}"

# 显示评估结果
if [ -f "${EVAL_RESULTS_DIR}/eval.json" ]; then
    echo ""
    echo "📊 评估结果:"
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

