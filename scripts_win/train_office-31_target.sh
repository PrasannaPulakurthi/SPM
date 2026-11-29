set CUBLAS_WORKSPACE_CONFIG=:4096:8

# amazon to dslr
python main_win.py seed=2022 use_wandb=false port=40001 memo="target" project="office-31" learn.epochs=100 learn.beta_spm=4.0 data.batch_size=32 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-31" data.source_domains="[amazon]" data.target_domains="[dslr]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-31/source" optim.lr=2e-4

# amazon to webcam
python main_win.py seed=2022 use_wandb=false port=40002 memo="target" project="office-31" learn.epochs=100 learn.beta_spm=4.0 data.batch_size=32 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-31" data.source_domains="[amazon]" data.target_domains="[webcam]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-31/source" optim.lr=2e-4

# dslr to amazon
python main_win.py seed=2022 use_wandb=false port=40003 memo="target" project="office-31" learn.epochs=100 learn.beta_spm=4.0 data.batch_size=32 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-31" data.source_domains="[dslr]" data.target_domains="[amazon]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-31/source" optim.lr=2e-4

# dslr to webcam
python main_win.py seed=2022 use_wandb=false port=40004 memo="target" project="office-31" learn.epochs=100 learn.beta_spm=4.0 data.batch_size=32 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-31" data.source_domains="[dslr]" data.target_domains="[webcam]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-31/source" optim.lr=2e-4

# webcam to amazon
python main_win.py seed=2022 use_wandb=false port=40005 memo="target" project="office-31" learn.epochs=100 learn.beta_spm=4.0 data.batch_size=32 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-31" data.source_domains="[webcam]" data.target_domains="[amazon]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-31/source" optim.lr=2e-4

# webcam to dslr
python main_win.py seed=2022 use_wandb=false port=40006 memo="target" project="office-31" learn.epochs=100 learn.beta_spm=4.0 data.batch_size=32 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-31" data.source_domains="[webcam]" data.target_domains="[dslr]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-31/source" optim.lr=2e-4
