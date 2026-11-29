set CUBLAS_WORKSPACE_CONFIG=:4096:8

python main_win.py train_source=true learn=source seed=2022 use_wandb=false port=40001 memo="source" project="office-31" data.data_root="datasets" data.workers=8 data.dataset="office-31" data.source_domains="[amazon]" data.target_domains="[amazon,dslr,webcam]" data.batch_size=64 learn.epochs=50 model_src.arch="resnet50" optim.lr=1e-3

python main_win.py train_source=true learn=source seed=2022 use_wandb=false port=40002 memo="source" project="office-31" data.data_root="datasets" data.workers=8 data.dataset="office-31" data.source_domains="[dslr]" data.target_domains="[amazon,dslr,webcam]" data.batch_size=64 learn.epochs=50 model_src.arch="resnet50" optim.lr=1e-3

python main_win.py train_source=true learn=source seed=2022 use_wandb=false port=40003 memo="source" project="office-31" data.data_root="datasets" data.workers=8 data.dataset="office-31" data.source_domains="[webcam]" data.target_domains="[amazon,dslr,webcam]" data.batch_size=64 learn.epochs=50 model_src.arch="resnet50" optim.lr=1e-3
