SRC_DOMAIN=$1
TGT_DOMAIN=$2
SRC_MODEL_DIR=${3:-output/office-home/source}
PORT=${4:-50000}

MEMO="target"
SEED="2022"

export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Supplement settings: batch 128, contrastive-loss weight 0.5, fixed 88 epochs.
python main.py \
seed=${SEED} port=${PORT} memo=${MEMO} use_wandb=false project="office-home" \
learn.epochs=88 \
learn.iterations=0 \
learn.num_neighbors=3 \
learn.mix_prob=0.8 \
learn.alpha_spm=8.0 \
learn.beta_spm=2.0 \
learn.lambda_ins=0.5 \
data.batch_size=128 \
data.aug_type="shuffle_patch_mix_o_all" \
learn.reweighting=true \
data.data_root="${PWD}/datasets" data.workers=8 \
data.dataset="office-home" data.source_domains="[${SRC_DOMAIN}]" data.target_domains="[${TGT_DOMAIN}]" \
model_src.arch="resnet50" \
model_tta.src_log_dir=${SRC_MODEL_DIR} \
optim.lr=2e-4
