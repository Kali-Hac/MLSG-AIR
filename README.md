![Python >=3.5](https://img.shields.io/badge/Python->=3.5-blue.svg)
![Tensorflow >=1.14.0](https://img.shields.io/badge/Tensorflow->=1.14.0-yellow.svg)
![Pytorch >=1.1.0](https://img.shields.io/badge/Pytorch->=1.1.0-green.svg)
![Faiss-gpu >= 1.6.3](https://img.shields.io/badge/Faiss->=1.6.3-orange.svg)

# Multi-Granularity Language-Skeleton Gait Prototype Learning with Adaptive Informative Reweighting for Unsupervised Person Re-Identification

## Introduction
This is the implementation of MLSG-AIR presented by "Multi-Granularity Language-Skeleton Gait Prototype Learning with Adaptive Informative Reweighting for Unsupervised Person Re-Identification".


## Environment
- Python >= 3.5
- Tensorflow-gpu >= 1.14.0
- Pytorch >= 1.1.0
- Faiss-gpu >= 1.6.3

Here we provide a configuration file to install the extra requirements (if needed):
```bash
conda install --file requirements.txt
```

**Note**: This file will not install tensorflow/tensorflow-gpu, faiss-gpu, pytroch/torch, please install them according to the cuda version of your graphic cards: [**Tensorflow**](https://www.tensorflow.org/install/pip), [**Pytorch**](https://pytorch.org/get-started/locally/). Take cuda 9.0 for example:
```bash
conda install faiss-gpu cuda90 -c pytorch
conda install pytorch==1.1.0 torchvision==0.3.0 cudatoolkit=9.0 -c pytorch
conda install tensorflow==1.14
conda install scikit-learn
```

## Datasets and Models
We provide three already **pre-processed datasets** (IAS-Lab, BIWI, KGBD) with various sequence lengths (**f=10/12/14/16**) [**here (pwd: xxxx)**](https://pan.baidu.com/s/1R7CEsyMJsEnZGFLqwvchBg) and the **pre-trained models** [**here (pwd: xxxx)**](https://pan.baidu.com/s/1ZjF19Ezf3857rYv8PbmHRg). Since we report the average performance of our approach on all datasets, here the provided models may produce better results than the paper. <br/>

Please download the pre-processed datasets and model files while unzipping them to ``Datasets/`` and ``ReID_Models/`` folders in the current directory. <br/>

**Note**: The access to the Vislab Multi-view KS20 dataset and RGB-estimated 3D gait dataset (3DGait) are available upon request. If you have signed the license agreement and been granted the right to use them, please email us with the signed agreement and we will share the complete pre-processed KS20 and 3DGait data. The original datasets can be downloaded here: [IAS-Lab](http://robotics.dei.unipd.it/reid/index.php/downloads), [BIWI](http://robotics.dei.unipd.it/reid/index.php/downloads), [KGBD](https://www.researchgate.net/publication/275023745_Kinect_Gait_Biometry_Dataset_-_data_from_164_individuals_walking_in_front_of_a_X-Box_360_Kinect_Sensor), [KS20](http://vislab.isr.ist.utl.pt/datasets/#ks20), [3DGait](https://github.com/lisqzqng/Video-based-gait-analysis-for-dementia?tab=readme-ov-file). 


## Model and Dataset Structure
The full folder structure for running the model should be as follows:
```bash
MLSG-AIR
├── MLSG-AIR.py
├── utils
├── CLIP_model
├── CLIP_checkpoints
├── Datasets
│   ├── IAS
│   ├── BIWI
│   ├── KGBD
│   └── ...
└── Gait_desriptions
    ├── D_1
    ├── D_2
    └── D_3
```

After downloading pre-processed datasets (including two datasets requiring licences), the complete folder structure of datasets should be as follows:
```bash
Datasets
├─ BIWI
│    └─ 12
│      ├─ test_npy_data
│      │    ├─ Still
│      │    └─ Walking
│      └─ train_npy_data
├─ IAS
│    └─ 12
│      ├─ test_npy_data
│      │    ├─ A
│      │    └─ B
│      └─ train_npy_data
├─ KGBD
│    └─ 12
│      ├─ test_npy_data
│      │    ├─ gallery
│      │    └─ probe
│      └─ train_npy_data
├─ KS20
│    └─ 12
│      ├─ test_npy_data
│      │    ├─ gallery
│      │    └─ probe
│      └─ train_npy_data
└─ 3DGait_D3
    └─ 12
      ├─ test_npy_data
      │    ├─ gallery
      │    └─ probe
      └─ train_npy_data
```

## Model Usage

To (1) train MLSG-AIR to obtain skeleton representations and (2) validate their effectiveness on the person re-ID task on a specific dataset (probe), please simply run the following command:  

```bash
python MLSG-AIR.py --dataset KS20 --probe probe

# Default options: --dataset KS20 --probe probe --length 12  --gpu 0
# --dataset [IAS, KS20, BIWI, KGBD]
# --probe ['probe' (the only probe for KS20 or KGBD), 'A' (for IAS-A probe), 'B' (for IAS-B probe), 'Walking' (for BIWI-Walking probe), 'Still' (for BIWI-Still probe)] 
# --length [10, 12, 14, 16] 
# --(H, fusion_lambda, eps, min_samples, lr, etc.) with default settings for each dataset
# --mode [Train (for training), Eval (for testing)]
# --gpu [0, 1, ...]

```
Please see ```MLSG-AIR.py``` for more details.

To print Rank-1 accuracy, Rank-5 accuracy, Rank-10 accuracy and mAP when applying different-granularity representations (coarse, medium, fine, and combination (final setting)) of the best model saved in default directory (```ReID_Models/(Dataset)/(Probe)```), run:

```bash
python MLSG-AIR.py --dataset KS20 --probe probe --mode Eval
```


## Application to Gait Prediction with RGB-estimated Skeletons

### Usage
To (1) train the MLSG-AIR to obtain skeleton representations and (2) validate their effectiveness on the gait-based disease prediction task on 3DGait, please simply run the following command:

```bash
python MLSG-AIR.py --dataset 3DGait_D3

# --length [12]  
# --(H, fusion_lambda, eps, min_samples, lr, etc.) with default settings for each dataset
# --gpu [0, 1, ...]

```

Please see ```MLSG-AIR.py``` for more details.


## License
MLSG-AIR is released under the MIT License. Our models and codes must only be used for the purpose of research.

