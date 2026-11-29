# <p align="center">Shuffle PatchMix (SPM)</p>

<p align="center">
  <a href="https://ieeexplore.ieee.org/document/11084606"><img src="https://img.shields.io/badge/IEEE ICIP-11084606-blue.svg" alt="IEEE ICIP 2025"></a>
  <a href="https://www.arxiv.org/abs/2505.24216"><img src="https://img.shields.io/badge/arXiv-2505.24216-red.svg" alt="arXiv"></a>
  <a href="https://www.youtube.com/watch?v=bMqM7S4x300"><img src="https://img.shields.io/badge/SPM-YouTube-b31b1b.svg" alt="YouTube"></a>
  <a href="https://huggingface.co/spaces/prasannareddyp/SPM"><img src="https://img.shields.io/badge/Demo-HF%20Spaces-orange.svg" alt="Demo"></a>
  <a href="https://huggingface.co/prasannareddyp/SPM"><img src="https://img.shields.io/badge/Hugging Face-SPM-white.svg" alt="Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

This is the official implementation of the **ICIP 2025** paper **"Shuffle PatchMix Augmentation with Confidence-Margin Weighted Pseudo-Labels for Enhanced Source-Free Domain Adaptation"**, by [Prasanna Reddy Pulakurthi](https://www.prasannapulakurthi.com/), [Majid Rabbani](https://www.rit.edu/directory/mxreee-majid-rabbani), [Jamison Heard](https://www.rit.edu/directory/jrheee-jamison-heard), [Sohail A. Dianat](https://www.rit.edu/directory/sadeee-sohail-dianat), [Celso M. de Melo](https://celsodemelo.net/), and [Raghuveer Rao](https://ieeexplore.ieee.org/author/37281258600).

![Main figure](assets/spm.png)

---

## Installation

1. Clone this repository.

    ~~~
    git clone https://github.com/PrasannaPulakurthi/SPM.git
    cd SPM
    ~~~
    
2. Install requirements using Python 3.9.

    ~~~
    conda create -n spm-env python=3.9
    conda activate spm-env
    ~~~

3. The code is tested with [Pytorch](https://pytorch.org/get-started/locally/) 1.7.1, CUDA 11.0.
    ~~~ 
    pip install torch==1.7.1+cu110 torchvision==0.8.2+cu110 -f https://download.pytorch.org/whl/torch_stable.html
    ~~~
    
4. Please also make sure to install additional packages using the following command.
    ~~~
    pip install -r requirements.txt
    ~~~

---

## Reproduce PACS

### **Prepare dataset**
Download PACS from [Kaggle](https://www.kaggle.com/datasets/nickfratto/pacs-dataset/data?select=pacs_data) or the [Official Website](https://domaingeneralization.github.io/), and put it under `${DATA_ROOT}`. The `.txt` files for the image labels are provided under `./datasets/PACS/`. The prepared directory would look like this:

```bash
${DATA_ROOT}
├── PACS
│   ├── photo
│   ├── art_painting
│   ├── cartoon
│   ├── sketch
│   ├── photo_list.txt
│   ├── art_painting_list.txt
│   ├── cartoon_list.txt
│   ├── sketch_list.txt
│   ├── acs_list.txt
│   ├── pcs_list.txt
```

`${DATA_ROOT}` is set to `./datasets/` by default, which can be modified in `configs/data/basic.yaml` or via the hydra command line interface `data.data_root=${DATA_ROOT}`.

### **Training**
The [hydra](https://github.com/facebookresearch/hydra) is used as the configuration system. By default, the working directory is `./output`, which can be changed directly from `configs/root.yaml` or via the hydra command line interface `workdir=${WORK_DIR}`.

PACS experiments are done for 6 domain shifts constructed from combinations of `Photo`, `Art_Painting`, `Cartoon`, and `Sketch`. Before the adaptation, we should have the source model. You may train the source model with the script `scripts/train_PACS_source.sh` as shown below. The pre-trained source models for seed 2022 are on [Hugging Face](https://huggingface.co/prasannareddyp/SPM) and are downloaded automatically (see [Source models](#source-models)).

After obtaining the source models, put them under `${SRC_MODEL_DIR}=./output/PACS/source` and run `scripts/train_PACS_target.sh` to execute the adaptation.

```bash
# train source model
bash scripts/train_PACS_source.sh <SOURCE_DOMAIN>
# example: bash scripts/train_PACS_source.sh photo

# train SPM SFDA
bash scripts/train_PACS_target.sh <SOURCE_DOMAIN> <TARGET_DOMAIN> <SRC_MODEL_DIR>
# example: bash scripts/train_PACS_target.sh photo art_painting "output/PACS/source" 
```

Expected accuracy (%), Tables 1 and 2 of the paper (AdaContrast reproduced with its public code):

| Single-target | P→A | P→C | P→S | A→P | A→C | A→S | Avg. |
|---|---|---|---|---|---|---|---|
| AdaContrast | 81.3 | 72.2 | 66.7 | 98.7 | 79.7 | 77.9 | 79.4 |
| **SPM** | **89.7** | **82.3** | **74.5** | **99.1** | **87.9** | **86.4** | **86.7** |

| Multi-target | P→A | P→C | P→S | A→P | A→C | A→S | Avg. |
|---|---|---|---|---|---|---|---|
| AdaContrast | 70.1 | 77.9 | 62.9 | 95.9 | 72.7 | 72.9 | 75.4 |
| **SPM** | **85.2** | **89.2** | **66.4** | **97.7** | **76.4** | **81.0** | **82.6** |

For Windows users, the commands can be found in `scripts_win/`.

---

## Reproduce VisDA-C

### **Prepare dataset**

Please download the [VisDA-C dataset](https://github.com/VisionLearningGroup/taskcv-2017-public/tree/master/classification), and put it under `${DATA_ROOT}`. The `.txt` files for the image labels are provided under `./datasets/VISDA-C/`. The prepared directory would look like this:

```bash
${DATA_ROOT}
├── VISDA-C
│   ├── train
│   ├── validation
│   ├── train_list.txt
│   ├── validation_list.txt
```

### **Training**

VISDA-C experiments are done for `train` to `validation` adaptation. Before the adaptation, we should have the source model. You may train the source model with the script `scripts/train_VISDA-C_source.sh` as shown below. The pre-trained source models for seed 2022 are on [Hugging Face](https://huggingface.co/prasannareddyp/SPM) and are downloaded automatically (see [Source models](#source-models)).

After obtaining the source models, put them under `${SRC_MODEL_DIR}=./output/VISDA-C/source` and run `scripts/train_VISDA-C_target.sh` to execute the adaptation.

```bash
# train source model
bash scripts/train_VISDA-C_source.sh

# train SPM SFDA
bash scripts/train_VISDA-C_target.sh <SRC_MODEL_DIR>
# example: bash scripts/train_VISDA-C_target.sh "output/VISDA-C/source" 
```

Expected per-class accuracy (%), Table 3 of the paper:

| Method | plane | bcycl | bus | car | horse | knife | mcycl | person | plant | sktbrd | train | truck | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Source only | 57.2 | 11.1 | 42.4 | 66.9 | 55.0 | 4.4 | 81.1 | 27.3 | 57.9 | 29.4 | 86.7 | 5.8 | 43.8 |
| AdaContrast | 97.0 | 84.7 | 84.0 | 77.3 | 96.7 | 93.8 | 91.9 | 84.8 | 94.3 | 93.1 | 94.1 | 49.7 | 86.8 |
| **SPM** | **98.1** | **87.9** | **86.7** | **86.2** | **97.7** | **94.8** | **93.3** | **85.6** | **95.9** | **95.6** | **95.5** | **55.3** | **89.4** |

For Windows users, the commands can be found in `scripts_win/`.

---

## Reproduce DomainNet-126

### **Prepare dataset**

Please download the [DomainNet dataset (cleaned version)](http://ai.bu.edu/M3SDA/), and put it under `${DATA_ROOT}`. Notice that we follow [MME](https://arxiv.org/abs/1904.06487) to use a subset that contains 126 classes from 4 domains. The `.txt` files for the image labels are provided under `./datasets/domainnet-126/`. The prepared directory would look like this:

```bash
${DATA_ROOT}
├── domainnet-126
│   ├── real
│   ├── sketch
│   ├── clipart
│   ├── painting
│   ├── real_list.txt
│   ├── sketch_list.txt
│   ├── clipart_list.txt
│   ├── painting_list.txt
```

### **Training**

DomainNet-126 experiments are done for 7 domain shifts constructed from combinations of `Real`, `Sketch`, `Clipart`, and `Painting`. Before the adaptation, we should have the source model. You may train the source model with the script `scripts/train_domainnet-126_source.sh` as shown below. The pre-trained source models for seed 2022 are on [Hugging Face](https://huggingface.co/prasannareddyp/SPM) and are downloaded automatically (see [Source models](#source-models)).

After obtaining the source models, put them under `${SRC_MODEL_DIR}=./output/domainnet-126/source` and run `scripts/train_domainnet-126_target.sh` to execute the adaptation.

```bash
# train source model
bash scripts/train_domainnet-126_source.sh <SOURCE_DOMAIN>
# example: bash scripts/train_domainnet-126_source.sh real

# train SPM SFDA
bash scripts/train_domainnet-126_target.sh <SOURCE_DOMAIN> <TARGET_DOMAIN> <SRC_MODEL_DIR>
# example: bash scripts/train_domainnet-126_target.sh real sketch "output/domainnet-126/source"
```

Expected accuracy (%), Table 4 of the paper:

| Method | R→C | R→P | P→C | C→S | S→P | R→S | P→R | Avg. |
|---|---|---|---|---|---|---|---|---|
| Source only | 55.5 | 62.7 | 53.0 | 46.9 | 50.1 | 46.3 | 75.0 | 55.6 |
| AdaContrast | 70.2 | 69.8 | 68.6 | 58.0 | 65.9 | 61.5 | 80.5 | 67.8 |
| **SPM** | **74.2** | **71.9** | **72.5** | **62.4** | **68.1** | **66.4** | **81.8** | **71.1** |

For Windows users, the commands can be found in `scripts_win/`.

---

## Reproduce Office-31 and Office-Home

These results are reported in the supplementary material (arXiv v2).

### **Prepare dataset**

Download both datasets into `./datasets`, verify the image counts, and generate the label files:

```bash
bash scripts/download_office.sh
```

If you already have [Office-31](https://faculty.cc.gatech.edu/~judy/domainadapt/) or [Office-Home](https://www.hemanthdv.org/officeHomeDataset.html), extract them under `${DATA_ROOT}/office-31` and `${DATA_ROOT}/office-home` and generate only the label files:

```bash
python usefull_files/create_office_lists.py --dataset office-31   --data_root ${DATA_ROOT}
python usefull_files/create_office_lists.py --dataset office-home --data_root ${DATA_ROOT}
```

Class indices follow alphabetically sorted class names (`datasets/office-*/office-*_categories.yaml`). Domain names are `amazon`, `dslr`, `webcam` (Office-31) and `art`, `clipart`, `product`, `real_world` (Office-Home).

### **Training**

The source models are available on [Hugging Face](https://huggingface.co/prasannareddyp/SPM) (`office-31/source/`, `office-home/source/`); they are downloaded automatically into `${SRC_MODEL_DIR}=./output/<dataset>/source` (see [Source models](#source-models)). You can also train your own with the source scripts.

```bash
# (optional) train source model
bash scripts/train_office-31_source.sh <SOURCE_DOMAIN>
bash scripts/train_office-home_source.sh <SOURCE_DOMAIN>

# train SPM SFDA
bash scripts/train_office-31_target.sh <SOURCE_DOMAIN> <TARGET_DOMAIN> <SRC_MODEL_DIR>
bash scripts/train_office-home_target.sh <SOURCE_DOMAIN> <TARGET_DOMAIN> <SRC_MODEL_DIR>
# example: bash scripts/train_office-home_target.sh art clipart "output/office-home/source"
```

Expected accuracy (%), supplementary material:

| Office-31 | A→D | A→W | D→A | D→W | W→A | W→D | Avg. |
|---|---|---|---|---|---|---|---|
| Source only | 81.5 | 75.7 | 61.6 | 96.0 | 63.2 | 99.0 | 79.5 |
| **SPM** | **95.8** | **94.0** | **77.7** | **99.0** | **74.5** | **99.4** | **90.0** |

| Office-Home | Ar→Cl | Ar→Pr | Ar→Rw | Cl→Ar | Cl→Pr | Cl→Rw | Pr→Ar | Pr→Cl | Pr→Rw | Rw→Ar | Rw→Cl | Rw→Pr | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Source only | 44.1 | 67.2 | 74.4 | 52.3 | 63.1 | 64.6 | 53.4 | 41.1 | 73.7 | 65.5 | 46.8 | 77.9 | 60.3 |
| **SPM** | **58.2** | **78.8** | **79.6** | **68.2** | **78.2** | **78.5** | **67.4** | **55.1** | **81.6** | **70.3** | **59.9** | **85.0** | **71.7** |

For Windows users, the commands for all domain pairs can be found in `scripts_win/`.

---

## Source models

The source models for all datasets (seed 2022) are on Hugging Face at [prasannareddyp/SPM](https://huggingface.co/prasannareddyp/SPM). If `${SRC_MODEL_DIR}/best_<domain>_2022.pth.tar` is missing when adaptation starts, it is downloaded automatically. To download them in advance:

```bash
pip install -U huggingface_hub
hf download prasannareddyp/SPM --local-dir output   # all datasets -> output/<dataset>/source/
```

---

## Demo - [[Hugging Face Spaces]](https://huggingface.co/spaces/prasannareddyp/SPM)

An interactive demo for generating SPM augmentation.

![HF Spaces](assets/HF_spaces.png)

---

## Citation
If you find this work valuable for your research, we kindly request that you cite the following paper:

```
@INPROCEEDINGS{pulakurthi2025shuffle,
  author={Pulakurthi, Prasanna Reddy and Rabbani, Majid and Heard, Jamison and Dianat, Sohail and de Melo, Celso M. and Rao, Raghuveer},
  booktitle={2025 IEEE International Conference on Image Processing (ICIP)}, 
  title={Shuffle PatchMix Augmentation with Confidence-Margin Weighted Pseudo-Labels for Enhanced Source-Free Domain Adaptation}, 
  year={2025},
  volume={},
  number={},
  pages={1702-1707},
  keywords={Training;Image processing;Noise;Benchmark testing;Semisupervised learning;Picture archiving and communication systems;Data models;Reliability;Noise measurement;Overfitting;Source-Free Domain Adaptation;Classification;Contrastive Learning;Pseudo-Labels;Self-Training},
  doi={10.1109/ICIP55913.2025.11084606}}
```

---

## Acknowledgement
Codebases from [AdaContrast](https://github.com/DianCh/AdaContrast) and [DRA](https://github.com/PrasannaPulakurthi/Foreground-Background-Augmentation).
