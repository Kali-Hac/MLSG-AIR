# Multi-Granularity Language-Skeleton Gait Prototype Contrast with Adaptive Informative Reweighting for Unsupervised Person Re-Identification

## Introduction
This is the official implementation of MLSG-AIR presented by "Multi-Granularity Language-Skeleton Gait Prototype Contrast with Adaptive Informative Reweighting for Unsupervised Person Re-Identification". The codes are used to reproduce experimental results of the proposed MLSG-AIR framework in the paper.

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

## Datasets and Pre-Trained Models
We provide three already **pre-processed datasets** (IAS-L, BIWI-L, KGBD-L) with various sequence lengths (**f=10/12/14/16**) at this [**Link**](https://pan.baidu.com/s/1VZRZW0rEj0IsMNNERnUiKA?pwd=d9n4), the **pre-trained CLIP model** at this [**Link**](https://pan.baidu.com/s/1RHcSVRFo9zIQmZ96c_FkfQ?pwd=ipgc).<br/>

Please download the pre-processed datasets into the current directory. <br/>

**Note**: The access to the Vislab Multi-view KS20 dataset and RGB-estimated 3D gait dataset (3DGait) are available upon request. If you have signed the license agreement and been granted the right to use them, please email us with the signed agreement and we will share the complete pre-processed KS20 and 3DGait data. The original datasets can be downloaded here: [KGBD](https://www.researchgate.net/publication/275023745_Kinect_Gait_Biometry_Dataset_-_data_from_164_individuals_walking_in_front_of_a_X-Box_360_Kinect_Sensor), [KS20](https://vislab.isr.tecnico.ulisboa.pt/vislab_multiview_ks20/), [3DGait](https://github.com/lisqzqng/Video-based-gait-analysis-for-dementia?tab=readme-ov-file), [IAS-Lab](http://robotics.dei.unipd.it/reid/index.php/downloads), [BIWI](http://robotics.dei.unipd.it/reid/index.php/downloads), [DNE](https://ieee-dataport.org/open-access/dne-113-smartphone-based-multi-test-digitized-neurological-examination-dataset), [KiMoRe](https://github.com/ulkudilemre/a-deep-learning-framework-for-assesing-physical-rehabilitation-exercises/tree/main/Kimore). 


## File Structure
The full folder structure for running the model should be as follows:
```bash
MLSG-AIR
├── MLSG-AIR.py
├── utils
├── CLIP_model
├── CLIP_checkpoints
├── Datasets
│   ├── IAS-L
│   ├── BIWI-L
│   ├── KGBD-L
│   └── ...
└── Gait_desriptions
    ├── D_1
    ├── D_2
    └── D_3
```
You can access and download key files here: [**CLIP_checkpoints/**](https://pan.baidu.com/s/1RHcSVRFo9zIQmZ96c_FkfQ?pwd=ipgc), [**Datasets/**](https://pan.baidu.com/s/1VZRZW0rEj0IsMNNERnUiKA?pwd=d9n4), [**Gait_desriptions/**](https://pan.baidu.com/s/1jlme4-iKR_0Q4-166iyW8g?pwd=h7v7).

After downloading pre-processed datasets (including two datasets requiring licences), the complete folder structure of datasets should be as follows:
```bash
Datasets
├─ BIWI-L
│    └─ 12
│      ├─ test_npy_data
│      │    ├─ Still
│      │    └─ Walking
│      └─ train_npy_data
├─ IAS-L
│    └─ 12
│      ├─ test_npy_data
│      │    ├─ A
│      │    └─ B
│      └─ train_npy_data
├─ KGBD-L
│    └─ 12
│      ├─ test_npy_data
│      │    ├─ gallery
│      │    └─ probe
│      └─ train_npy_data
├─ KS20-L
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


## Dataset and Gait Cycle (GC) Pre-Processing
To (1) extract 3D skeleton sequences of length **f=6/10/12/14/16** from original datasets, (2) extract gait cycles from skeleton sequences, (3) leverage different LLMs to generate linguistic gait-cycle descriptions,  and (4) process them in a unified format (``.npy``) for the model inputs, please run the script ``Dataset_GC_Preprocess.py``.

**Note**: 
- The API keys for different LLM platforms in the script should be correctly set before running.
- If you hope to preprocess manually (or *you can get the [already preprocessed data](https://pan.baidu.com/s/1VZRZW0rEj0IsMNNERnUiKA?pwd=d9n4)*), please first download and unzip the original datasets to the current directory with the above folder structure. The KS20 data need first transforming ".mat" to ".txt".
- If you are interested in the complete preprocessing of KS20, please contact us and we will share. We recommend to directly download the preprocessed data.

## Model Usage

To (1) train MLSG-AIR to obtain skeleton representations and (2) validate their effectiveness on the person re-ID task on a specific dataset (probe), please simply run the following command:  

```bash
python MLSG-AIR.py --dataset KS20-L --probe probe

# Default options: --dataset KS20-L --probe probe --length 12  --gpu 0
# --dataset [IAS-L, KS20-L, BIWI-L, KGBD-L]
# --probe ['probe' (the probe for KS20-L or KGBD-L), 'A' (for IAS-L (A) probe), 'B' (for IAS-L (B) probe), 'W' (for BIWI-L (W) probe), 'S' (for BIWI-L (S) probe)] 
# --length [10, 12, 14, 16] 
# --(H, fusion_lambda, eps, min_samples, lr, etc.) with default settings for each dataset
# --mode [Train (for training), Eval (for testing)]
# --gpu [0, 1, ...]

```
Please see ```MLSG-AIR.py``` for more details.

To print Rank-1 accuracy, Rank-5 accuracy, Rank-10 accuracy and mAP when applying different-granularity representations (coarse, medium, fine, and combination (final setting)) of the best model saved in default directory (```ReID_Models/(Dataset)/(Probe)```), run:

```bash
python MLSG-AIR.py --dataset KS20-L --probe probe --mode Eval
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

