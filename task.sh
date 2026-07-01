#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

source /mnt/petrelfs/caojie1/anaconda3/etc/profile.d/conda.sh
conda activate comol

export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export HF_HOME=${HF_HOME:-/mnt/dhwfile/raise/user/caojie/huggingface}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}

METHOD=${METHOD:-static_random}
BASE_MODEL_PATH=${BASE_MODEL_PATH:-meta-llama/Llama-3.1-8B}
DATASET_PATH=${DATASET_PATH:-/mnt/petrelfs/caojie1/projects/CoMoL/datasets/commonsense170k}
EVAL_DATA_PATH=${EVAL_DATA_PATH:-/mnt/petrelfs/caojie1/projects/CoMoL/datasets/math_commonsense}
OUTPUT_ROOT=${OUTPUT_ROOT:-/mnt/dhwfile/raise/user/caojie/loraplusM/outputs/commonsense170k}
RANK=${RANK:-32}
LORA_LR=${LORA_LR:-1e-4}
MODULE_LR=${MODULE_LR:-1e-5}
LORA_DROPOUT=${LORA_DROPOUT:-0.1}
COMP_RATIO=${COMP_RATIO:-0.02}
SELECTION_INTERVAL=${SELECTION_INTERVAL:-50}
NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-1}
LORA_OPTIMIZER_DTYPE=${LORA_OPTIMIZER_DTYPE:-bf16}
MODULE_OPTIMIZER_DTYPE=${MODULE_OPTIMIZER_DTYPE:-bf16}
RUN_NAME=${RUN_NAME:-llama-3-1-8b-${METHOD}-qkvogateupdown-rank${RANK}-commonsense170k-ratio${COMP_RATIO}-block${SELECTION_INTERVAL}-loralr${LORA_LR}-modulelr${MODULE_LR}}
EVAL_AFTER_TRAIN=${EVAL_AFTER_TRAIN:-1}
MAX_LENGTH=${MAX_LENGTH:-256}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-2}
WARMUP_STEPS=${WARMUP_STEPS:-200}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-false}
SAVE_MERGED_MODEL=${SAVE_MERGED_MODEL:-true}

python train.py \
  --model_path="${BASE_MODEL_PATH}" \
  --data_path="${DATASET_PATH}" \
  --method="${METHOD}" \
  --lora_rank="${RANK}" \
  --lora_dropout="${LORA_DROPOUT}" \
  --target_modules \
  q_proj \
  k_proj \
  v_proj \
  o_proj \
  gate_proj \
  up_proj \
  down_proj \
  --max_length="${MAX_LENGTH}" \
  --batch_size="${TRAIN_BATCH_SIZE}" \
  --gradient_accumulation_steps="${GRADIENT_ACCUMULATION_STEPS}" \
  --num_train_epochs="${NUM_TRAIN_EPOCHS}" \
  --learning_rate="${LORA_LR}" \
  --module_learning_rate="${MODULE_LR}" \
  --lr_scheduler_type=constant_with_warmup \
  --warmup_steps="${WARMUP_STEPS}" \
  --weight_decay=0.0 \
  --selection_interval="${SELECTION_INTERVAL}" \
  --compensation_ratio="${COMP_RATIO}" \
  --lora_optimizer_dtype="${LORA_OPTIMIZER_DTYPE}" \
  --module_optimizer_dtype="${MODULE_OPTIMIZER_DTYPE}" \
  --gradient_checkpointing="${GRADIENT_CHECKPOINTING}" \
  --save_merged_model="${SAVE_MERGED_MODEL}" \
  --output_dir="${OUTPUT_ROOT}" \
  --run_name="${RUN_NAME}"

if [[ "${EVAL_AFTER_TRAIN}" == "1" ]]; then
  MODEL_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
  python test_commonsense.py \
    --model_path="${MODEL_DIR}" \
    --data_path="${EVAL_DATA_PATH}" \
    --max_new_tokens=64 \
    --batch_size=256

  python evaluate_commonsense.py --predict_file "${MODEL_DIR}/predictions/boolq_responses.jsonl"
fi
