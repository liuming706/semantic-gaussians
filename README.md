# Semantic Gaussians: Open-Vocabulary Scene Understanding with 3D Gaussian Splatting

<p align="left">
    <a href='https://arxiv.org/pdf/2403.15624.pdf'>
      <img src='https://img.shields.io/badge/Paper-PDF-red?style=plastic&logo=adobeacrobatreader&logoColor=red' alt='Paper PDF'>
    </a>
    <a href='https://arxiv.org/abs/2403.15624'>
      <img src='https://img.shields.io/badge/Paper-arXiv-green?style=plastic&logo=arXiv&logoColor=green' alt='Paper arXiv'>
    </a>
    <a href='https://semantic-gaussians.github.io/'>
      <img src='https://img.shields.io/badge/Project-Page-blue?style=plastic&logo=Google%20chrome&logoColor=blue' alt='Project Page'>
    </a>
</p>

This repository is the official implemetation of the paper "[Semantic Gaussians: Open-Vocabulary Scene Understanding with 3D Gaussian Splatting](https://arxiv.org/abs/2403.15624)".

<div align=center>
<img src='./assets/teaser.png' width=80%>
</div>

## Abstract

Open-vocabulary 3D scene understanding presents a significant challenge in computer vision, with wide-ranging applications in embodied agents and augmented reality systems. Previous approaches have adopted Neural Radiance Fields (NeRFs) to analyze 3D scenes. In this paper, we introduce Semantic Gaussians, a novel open-vocabulary scene understanding approach based on 3D Gaussian Splatting. Our key idea is distilling pretrained 2D semantics into 3D Gaussians. We design a versatile projection approach that maps various 2D semantic features from pretrained image encoders into a novel semantic component of 3D Gaussians, without the additional training required by NeRFs. We further build a 3D semantic network that directly predicts the semantic component from raw 3D Gaussians for fast inference. We explore several applications of Semantic Gaussians: semantic segmentation on ScanNet-20, where our approach attains a 9.3\% mIoU and 6.5\% mAcc improvement over prior open-vocabulary scene understanding counterparts; object part segmentation, scene editing, and spatial-temporal segmentation with better qualitative results over 2D and 3D baselines, highlighting its versatility and effectiveness on supporting diverse downstream tasks.

## Prerequisites

This code has been tested on Ubuntu 22.04 and NVIDIA RTX 4090. We recommend to use Linux and an NVIDIA GPU with ≥ 16GB VRAM. This repository may support Windows machines but it was not evaluated. It cannot support MacOS system as it requires CUDA.

## Install

1. Clone our repository (remember to add the `--recursive` argument to clone submodules).

    ```bash
    git clone https://github.com/sharinka0715/semantic-gaussians --recursive
    cd semantic-gaussians
    ```

2. Create individual virtual environment (or use existing environments with CUDA Development kit and corresponding version of PyTorch).
    ```bash
    conda env create -f environment.yaml
    conda activate sega
    ```

3. Install additional dependencies with pip as many of them need to be compiled.
```bash
conda activate sega
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
conda install -c nvidia cuda-nvcc=12.8 cuda-cudart-dev=12.8 -y
source /home/ubt/miniconda3/bin/activate sega
SP=/home/ubt/miniconda3/envs/sega/lib/python3.9/site-packages

mkdir -p "$CONDA_PREFIX/include" "$CONDA_PREFIX/lib"

ln -sf "$SP/nvidia/cusparse/include/cusparse.h" "$CONDA_PREFIX/include/cusparse.h"
ln -sf "$SP/nvidia/cublas/include/cublas_v2.h" "$CONDA_PREFIX/include/cublas_v2.h"
ln -sf "$SP/nvidia/cusolver/include/cusolverDn.h" "$CONDA_PREFIX/include/cusolverDn.h"
ln -sf "$SP/nvidia/cusolver/include/cusolver_common.h" "$CONDA_PREFIX/include/cusolver_common.h" 2>/dev/null || true

ln -sf "$SP/nvidia/cusparse/lib/libcusparse.so.12" "$CONDA_PREFIX/lib/libcusparse.so.12"
ln -sf "$SP/nvidia/cublas/lib/libcublas.so.12" "$CONDA_PREFIX/lib/libcublas.so.12"
ln -sf "$SP/nvidia/cublas/lib/libcublasLt.so.12" "$CONDA_PREFIX/lib/libcublasLt.so.12"
ln -sf "$SP/nvidia/cusolver/lib/libcusolver.so.11" "$CONDA_PREFIX/lib/libcusolver.so.11" 2>/dev/null || true
ln -sf "$SP/nvidia/cusolver/lib/libcusolver.so.12" "$CONDA_PREFIX/lib/libcusolver.so.12" 2>/dev/null || true

export CUDA_HOME=$CONDA_PREFIX
export PATH=$CONDA_PREFIX/bin:$PATH
export C_INCLUDE_PATH=$CONDA_PREFIX/include:$C_INCLUDE_PATH
export CPLUS_INCLUDE_PATH=$CONDA_PREFIX/include:$CPLUS_INCLUDE_PATH
export LIBRARY_PATH=$CONDA_PREFIX/lib:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

git config --global http.version HTTP/1.1
git clone --depth 1 https://github.com/zhanghang1989/PyTorch-Encoding.git /tmp/PyTorch-Encoding
pip install --no-build-isolation /tmp/PyTorch-Encoding -i https://pypi.org/simple
git clone --depth 1 https://github.com/openai/CLIP.git /tmp/CLIP
pip install --no-build-isolation /tmp/CLIP -i https://pypi.org/simple
git clone --depth 1 https://github.com/facebookresearch/detectron2.git /tmp/detectron2
pip install --no-build-isolation /tmp/detectron2 -i https://pypi.org/simple
pip install --no-build-isolation submodules/rgbd-rasterization -i https://pypi.org/simple
pip install --no-build-isolation submodules/channel-rasterization -i https://pypi.org/simple
pip install --no-build-isolation submodules/simple-knn -i https://pypi.org/simple
pip install --no-build-isolation submodules/segment-anything -i https://pypi.org/simple
pip install tensorflow==2.15.0
pip install -r requirements.txt -i https://pypi.org/simple
pip install setuptools==66.0.0
pip install pandas
```

4. Compile and install MinkowskiEngine through anaconda, recommending to install through [official instructions](https://github.com/NVIDIA/MinkowskiEngine?tab=readme-ov-file#installation).
    ```bash
    # Here is an example only for Anaconda, CUDA 11.x
    conda install openblas-devel -c anaconda
    pip install git+https://github.com/NVIDIA/MinkowskiEngine -v --no-deps --install-option="--blas_include_dirs=${CONDA_PREFIX}/include" --install-option="--blas=openblas"
    # 新版 pip （ubuntu22.04+5090）
    export TORCH_NVCC_FLAGS="-Xfatbin -compress-all"
    export CUDA_SM_LIST="6.0 6.1 6.2 7.0 7.2 7.5 8.0 8.6 8.9 9.0 12.0"
    export CMAKE_CUDA_ARCHITECTURES="${CUDA_SM_LIST}"
    export TORCH_CUDA_ARCH_LIST="${CUDA_SM_LIST}"

    export TORCH_CUDA_ARCH_LIST="8.6;8.9"
    export CC=/usr/bin/gcc-11
    export CXX=/usr/bin/g++-11
    export CPATH=/usr/include/x86_64-linux-gnu:$CPATH
    sudo apt-get update
    
    sudo apt-get install -y \
        git \
        ninja-build \
        cmake \
        build-essential \
        libopenblas-dev \
        xterm \
        xauth \
        openssh-server \
        tmux \
        wget \
        mate-desktop-environment-core
    git clone https://github.com/CiSong10/MinkowskiEngine.git
    cd MinkowskiEngine
    git checkout cuda12-installation
    sed -i '/sources=.*BIND_FILES.*/a\        define_macros=[('"'"'NVTX_DISABLE'"'"', None)],' setup.py
    sudo sed -i \
's/\bauto __raw = __to_address(__r.get());/auto __raw = std::__to_address(__r.get());/' \
/usr/include/c++/11/bits/shared_ptr_base.h
    sed -i \
's/\bauto __raw = __to_address(__r.get());/auto __raw = std::__to_address(__r.get());/' \
/home/ubt/miniconda3/envs/sega/lib/gcc/x86_64-conda-linux-gnu/14.3.0/include/c++/bits/shared_ptr_base.h

    python setup.py clean
    
    rm -rf build
    
    python setup.py install --force_cuda --blas=openblas
    ```

## Prepare Dataset and Pretrained 2D Models

### Data structure

This repository supports three formats of dataset for 3D Gaussians Splatting:
* Blender format
    ```
    scene_name
    |-- images/
    |-- points3d.ply
    |-- transforms_train.json
    ```
* COLMAP format
    ```
    scene_name
    |-- images/
    |-- sparse/
    |   |-- 0
    |   |   |-- cameras.bin
    |   |   |-- points3D.bin
    ```
* ScanNet format
    ```
    scene_name
    |-- color/
    |-- intrnsic/
    |-- pose/
    |-- points3d.ply
    ```
Blender and COLMAP formats are originally supported by 3D Gaussian Splatting and many NeRF-based works. You can easily prepare your dataset as these two format.

The ScanNet dataset can be extracted by `tools/scannet_sens_reader.py`. You can also use `tools/unzip_lable_filt.py` to extract ground truth semantic labels in ScanNet-20 dataset.
```bash
# An example used for experiments in paper
python tools/scannet_sens/reader.py --input_path /PATH/TO/YOUR/scene0000_00 --output_path /PATH/TO/YOUR/OUTPUT/scene0000_00
```

### Datasets Used in Paper
| Dataset Name | Download Link                                                                                                             | Format                     |
| ------------ | ------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| ScanNet      | [Official GitHub link](https://github.com/ScanNet/ScanNet)                                                                | ScanNet (need pre-process) |
| MVImgNet     | [Official GitHub link](https://github.com/GAP-LAB-CUHK-SZ/MVImgNet)                                                       | COLMAP                     |
| CMU Panoptic | [Official Page](http://domedb.perception.cs.cmu.edu/), [Dynamic 3D Gaussians Page](https://dynamic3dgaussians.github.io/) | Other (need pre-process)   |
| Mip-NeRF 360 | [Official Project Page](https://jonbarron.info/mipnerf360/)                                                               | COLMAP                     |

### Pretrained 2D Vision-Language Models

You should put these downloaded pretrained checkpoints under the `./weight/` folder, or you can modify the saving path in YAML configs.

| Model Name | Checkpoint     | Download Link                                                                                                                                                                                                                                                     |
| ---------- | -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CLIP       | ViT-L/14@336px | Automatically download by `openai/CLIP`                                                                                                                                                                                                                           |
| OpenSeg    | Default        | [Google Drive](https://drive.google.com/file/d/1DgyH-1124Mo8p6IUJ-ikAiwVZDDfteak/view), [Official Repo](https://github.com/tensorflow/tpu/tree/master/models/official/detection/projects/openseg)                                                                 |
| LSeg       | Model for Demo | [Google Drive](https://drive.google.com/file/d/1FTuHY1xPUkM-5gaDtMfgCl3D0gR89WV7/view?usp=sharing), [Official Repo](https://github.com/isl-org/lang-seg)                                                                                                          |
| SAM        | ViT-H          | [Direct Link](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth), [Official Repo](https://github.com/facebookresearch/segment-anything?tab=readme-ov-file#model-checkpoints)                                                                   |
| VLPart     | Swin-Base      | [Direct Link](https://github.com/Cheems-Seminar/grounded-segment-any-parts/releases/download/v1.0/swinbase_part_0a0000.pth), [Grounded Segment Any Parts Repo](https://github.com/Cheems-Seminar/grounded-segment-any-parts?tab=readme-ov-file#model-checkpoints) |

## Usage

This repository has 4 entries to start a program. Every entry has its corresponding config YAML file. You only need to run `python xxx.py`, all configs are in YAML files.

* `train.py`: Train normal RGB gaussians. Code mainly from 3D Gaussian Splatting official repository.
    
    config: `config/official_train.yaml`.
    
    This will output 3D Gaussians under `output/` folder.
```bash
 # example
python train.py
```

* `fusion.py`: Apply 2D versatile projection.
    
    config: `config/fusion_scannet.yaml`.

    This will output fused features under `config.fusion.out_dir`
```bash
 # example
python fusion.py
```
* `distill.py`: Train 3D semantic network.
    
    config: `config/distill_scannet.yaml`.

    This will output 3D semantic network checkpoints in `results_distlll/` folder.
```bash
 # example
python distill.py
```
* `eval_segmentation.py`: Evaluate the semantic segmentation performance on ScanNet dataset.
    
    config: `config/eval.yaml`.

    This will print the evaluation results on the screen.

* `view_viser.py`: View the semantic Gaussians. Need 2D projected results (*.pt) and original RGB Gaussians.
    
    config: `config/view_scannet.yaml`.

    This will open a web service supported by [viser](https://github.com/nerfstudio-project/viser).
```bash
 # example
python view_viser.py
```

## Acknowledgements

We appreciate the works below as this repository is heavily based on them:

[[SIGGRAPH 2023] 3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://github.com/graphdeco-inria/gaussian-splatting)

[[CVPR 2023] OpenScene: 3D Scene Understanding with Open Vocabularies](https://github.com/pengsongyou/openscene)

[[ECCV 2022] OpenSeg: Scaling Open-Vocabulary Image Segmentation with Image-Level Labels](https://github.com/tensorflow/tpu/blob/master/models/official/detection/projects/openseg/)

[[Cheems Seminar] Grounded Segment Anything: From Objects to Parts](https://github.com/Cheems-Seminar/grounded-segment-any-parts)


## News

- [2024.07] We fix some dependency problems in our code. Add LSeg modules.

- [2024.05] We release our initial version of implemetation.

## Citation

```bibtex
@misc{guo2024semantic,
    title={Semantic Gaussians: Open-Vocabulary Scene Understanding with 3D Gaussian Splatting}, 
    author={Jun Guo and Xiaojian Ma and Yue Fan and Huaping Liu and Qing Li},
    year={2024},
    eprint={2403.15624},
    archivePrefix={arXiv},
    primaryClass={cs.CV}
  }
```
