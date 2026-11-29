SRC_DOMAIN=$1

PORT=${2:-50000}
MEMO="source"
SEED="2022"

export CUBLAS_WORKSPACE_CONFIG=:4096:8

python main.py train_source=true learn=source \
seed=${SEED} port=${PORT} memo=${MEMO} use_wandb=false project="office-home" \
data.data_root="${PWD}/datasets" data.workers=8 \
data.dataset="office-home" data.source_domains="[${SRC_DOMAIN}]" data.target_domains="[art,clipart,product,real_world]" \
data.batch_size=64 \
learn.epochs=50 \
model_src.arch="resnet50" \
optim.lr=1e-3
