SRC_DOMAIN=$1
TGT_DOMAIN=$2
SRC_MODEL_DIR=${3:-output/office-31/source}
PORT=${4:-40000}

MEMO="target"
SEED="2022"

export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Supplement settings: batch 32, b=4, 100 epochs (with the default 3,000-iteration minimum).
python main.py \
seed=${SEED} port=${PORT} memo=${MEMO} use_wandb=false project="office-31" \
learn.epochs=100 \
learn.num_neighbors=3 \
learn.mix_prob=0.8 \
learn.alpha_spm=8.0 \
learn.beta_spm=4.0 \
data.batch_size=32 \
data.aug_type="shuffle_patch_mix_o_all" \
learn.reweighting=true \
data.data_root="${PWD}/datasets" data.workers=8 \
data.dataset="office-31" data.source_domains="[${SRC_DOMAIN}]" data.target_domains="[${TGT_DOMAIN}]" \
model_src.arch="resnet50" \
model_tta.src_log_dir=${SRC_MODEL_DIR} \
optim.lr=2e-4
