set CUBLAS_WORKSPACE_CONFIG=:4096:8

python main_win.py train_source=true learn=source seed=2022 use_wandb=false port=50001 memo="source" project="office-home" data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[art]" data.target_domains="[art,clipart,product,real_world]" data.batch_size=64 learn.epochs=50 model_src.arch="resnet50" optim.lr=1e-3

python main_win.py train_source=true learn=source seed=2022 use_wandb=false port=50002 memo="source" project="office-home" data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[clipart]" data.target_domains="[art,clipart,product,real_world]" data.batch_size=64 learn.epochs=50 model_src.arch="resnet50" optim.lr=1e-3

python main_win.py train_source=true learn=source seed=2022 use_wandb=false port=50003 memo="source" project="office-home" data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[product]" data.target_domains="[art,clipart,product,real_world]" data.batch_size=64 learn.epochs=50 model_src.arch="resnet50" optim.lr=1e-3

python main_win.py train_source=true learn=source seed=2022 use_wandb=false port=50004 memo="source" project="office-home" data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[real_world]" data.target_domains="[art,clipart,product,real_world]" data.batch_size=64 learn.epochs=50 model_src.arch="resnet50" optim.lr=1e-3
