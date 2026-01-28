#!/bin/bash
set -euo pipefail

: '
LEOPARD Noise-Augmented View - 단일 실험 실행 스크립트

Usage examples:
$ ./run_fixed_timediff.sh amazon_video 0.2 1.0
'

dataset="${1:?dataset required}"
history_length="${2:?history_length required (float or 'latest')}"
PR_cl_weight="${3:?PR_cl_weight required (float)}"

# 고정된 timediff 파라미터
timediff_scale_method="log"
timediff_embed_layers="1"
timediff_activation="leaky_relu"
timediff_separate_encoder="false"

# 고정 하이퍼파라미터
model="JODIE_LEOPARD_PR"
tau=0.2
timediff_embed_dim=16

# 모델 이름에 실험 설정 포함
if [ "$timediff_separate_encoder" = "true" ]; then
    encoder_type="sep_enc"
else
    encoder_type="shared_enc"
fi

model_name="${model}_${timediff_scale_method}_l${timediff_embed_layers}_${timediff_activation}_${encoder_type}"

# GPU 설정
GPU=0

# 인자 구성
COMMON_ARGS=(--model "$model_name" --gpu="$GPU" --timediff_embed_dim "$timediff_embed_dim" --timediff_embed_layers "$timediff_embed_layers" --timediff_activation "$timediff_activation" --timediff_scale_method "$timediff_scale_method")

CL_ARGS=(--tau "$tau" --PR_cl_weight "$PR_cl_weight" --history_length "$history_length")

TAG="hl${history_length}_clw${PR_cl_weight}_tau${tau}"
LOG_DIR="./log/${dataset}"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/${model_name}__${TAG}.log"

echo "=========================================="
echo "Dataset: $dataset"
echo "Scale Method: $timediff_scale_method"
echo "Layers: $timediff_embed_layers"
echo "Activation: $timediff_activation"
echo "Encoder: $encoder_type"
echo "Model: $model_name"
echo "=========================================="

python -u train.py \
  --epochs 1000 \
  --network "$dataset" \
  "${COMMON_ARGS[@]}" \
  "${CL_ARGS[@]}" \
  >> "$LOG_FILE"

python test.py \
  --network "$dataset" \
  "${COMMON_ARGS[@]}" \
  "${CL_ARGS[@]}" \
  >> "$LOG_FILE"

python alert.py --script "${dataset}_${model_name}__${TAG}"

echo "Experiment completed: $model_name"
