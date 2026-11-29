set CUBLAS_WORKSPACE_CONFIG=:4096:8

# art to clipart
python main_win.py seed=2022 use_wandb=false port=50001 memo="target" project="office-home" learn.epochs=88 learn.iterations=0 learn.beta_spm=2.0 learn.lambda_ins=0.5 data.batch_size=128 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[art]" data.target_domains="[clipart]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-home/source" optim.lr=2e-4

# art to product
python main_win.py seed=2022 use_wandb=false port=50002 memo="target" project="office-home" learn.epochs=88 learn.iterations=0 learn.beta_spm=2.0 learn.lambda_ins=0.5 data.batch_size=128 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[art]" data.target_domains="[product]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-home/source" optim.lr=2e-4

# art to real_world
python main_win.py seed=2022 use_wandb=false port=50003 memo="target" project="office-home" learn.epochs=88 learn.iterations=0 learn.beta_spm=2.0 learn.lambda_ins=0.5 data.batch_size=128 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[art]" data.target_domains="[real_world]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-home/source" optim.lr=2e-4

# clipart to art
python main_win.py seed=2022 use_wandb=false port=50004 memo="target" project="office-home" learn.epochs=88 learn.iterations=0 learn.beta_spm=2.0 learn.lambda_ins=0.5 data.batch_size=128 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[clipart]" data.target_domains="[art]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-home/source" optim.lr=2e-4

# clipart to product
python main_win.py seed=2022 use_wandb=false port=50005 memo="target" project="office-home" learn.epochs=88 learn.iterations=0 learn.beta_spm=2.0 learn.lambda_ins=0.5 data.batch_size=128 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[clipart]" data.target_domains="[product]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-home/source" optim.lr=2e-4

# clipart to real_world
python main_win.py seed=2022 use_wandb=false port=50006 memo="target" project="office-home" learn.epochs=88 learn.iterations=0 learn.beta_spm=2.0 learn.lambda_ins=0.5 data.batch_size=128 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[clipart]" data.target_domains="[real_world]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-home/source" optim.lr=2e-4

# product to art
python main_win.py seed=2022 use_wandb=false port=50007 memo="target" project="office-home" learn.epochs=88 learn.iterations=0 learn.beta_spm=2.0 learn.lambda_ins=0.5 data.batch_size=128 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[product]" data.target_domains="[art]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-home/source" optim.lr=2e-4

# product to clipart
python main_win.py seed=2022 use_wandb=false port=50008 memo="target" project="office-home" learn.epochs=88 learn.iterations=0 learn.beta_spm=2.0 learn.lambda_ins=0.5 data.batch_size=128 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[product]" data.target_domains="[clipart]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-home/source" optim.lr=2e-4

# product to real_world
python main_win.py seed=2022 use_wandb=false port=50009 memo="target" project="office-home" learn.epochs=88 learn.iterations=0 learn.beta_spm=2.0 learn.lambda_ins=0.5 data.batch_size=128 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[product]" data.target_domains="[real_world]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-home/source" optim.lr=2e-4

# real_world to art
python main_win.py seed=2022 use_wandb=false port=50010 memo="target" project="office-home" learn.epochs=88 learn.iterations=0 learn.beta_spm=2.0 learn.lambda_ins=0.5 data.batch_size=128 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[real_world]" data.target_domains="[art]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-home/source" optim.lr=2e-4

# real_world to clipart
python main_win.py seed=2022 use_wandb=false port=50011 memo="target" project="office-home" learn.epochs=88 learn.iterations=0 learn.beta_spm=2.0 learn.lambda_ins=0.5 data.batch_size=128 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[real_world]" data.target_domains="[clipart]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-home/source" optim.lr=2e-4

# real_world to product
python main_win.py seed=2022 use_wandb=false port=50012 memo="target" project="office-home" learn.epochs=88 learn.iterations=0 learn.beta_spm=2.0 learn.lambda_ins=0.5 data.batch_size=128 learn.num_neighbors=3 learn.mix_prob=0.8 learn.alpha_spm=8.0 data.aug_type="shuffle_patch_mix_o_all" learn.reweighting=true data.data_root="datasets" data.workers=8 data.dataset="office-home" data.source_domains="[real_world]" data.target_domains="[product]" model_src.arch="resnet50" model_tta.src_log_dir="output/office-home/source" optim.lr=2e-4
