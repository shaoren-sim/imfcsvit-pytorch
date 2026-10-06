# ImFCSViT PyTorch
This code serves as the base for the deep learning approach discussed in [the ImFCSViT paper](), but it also contains the components necessary to build a generalized deep learning framework for the Imaging FCS modality.

This includes:
1. End-to-end training and inference scripts for Vision Transformer (ViT) and [ImFCSNet](https://www.sciencedirect.com/science/article/pii/S000634952304119X), based on [PyTorch](https://pytorch.org/get-started/locally/).
2. Modular components for simulating training data, based on [Numba](https://numba.pydata.org/) for just-in-time CUDA compilation.
3. Extensible and extensively documented codebase to include your own models or simulation code.
4. Interactive viewer based on [Napari](https://napari.org/stable/index.html).
5. ONNX-based exporting for standalone, PyTorch-less inference.

This code is built upon the [FCS Videos codebase](https://github.com/Biophysical-Fluorescence-Laboratory/fcs-videos-imfcsnet-pytorch) that accompanied the paper [FCS videos: Fluorescence correlation spectroscopy in space and time](www.sciencedirect.com/science/article/abs/pii/S0304416524001594).

# Setup
If you have already set up your environment (`uv` or `conda`), jump to the [Quick Start](#quick-start) section below.

To run this code, a Python environment is required. Following best practices, using a dedicated environment is required. We provide two options for running the code, based on [uv](https://docs.astral.sh/uv/) and [Conda](https://www.anaconda.com/download).

> **Warning** Model training **requires a CUDA-compatible Nvidia GPU** due to the GPU-based simulations used for training set generation. Model evaluation and inference does not require an Nvidia GPU.

> **Note** You only need to setup one of `uv` or `conda`, not both. If you are comfortable with Python dependency management, you can also use your package management solution of choice. These recommendations aim to avoid unnecessary installs to your system's native Python installation, isolating changes to the ImFCSViT environment specifically.


## uv
Install `uv` as per the instructions here: https://docs.astral.sh/uv/#installation. We recommend using the [PyPI installation method](https://docs.astral.sh/uv/getting-started/installation/#pypi).

`uv` manages dependencies based on the included `pyproject.toml` file, while keeping dependencies isolated on a per-project basis.

All required dependencies will be automatically installed when you run any code for the first time (*i.e.*, when you first execute a command with `uv run`). However, if you want to prepare the environment beforehand, while in the root folder (*i.e.*, the folder with `pyproject.toml`), run `uv sync`.

## Conda
### Conda Environment Manager
If you do not have Conda installed, we recommend the lightweight Miniconda installer: https://docs.anaconda.com/miniconda/.

```bash
# On Linux
mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm -rf ~/miniconda3/miniconda.sh
```

### Python Environment Creation

Next, create a Python environment to install the required libraries for this codebase.

```bash
$ conda create -n torch python=3.11
$ conda activate torch
```

By running `conda activate torch`, you are now within the `torch` environment. Remember to run the command whenever you want to use this codebase, as the installed libraries will be isolated to this specific environment.

### Installing Libraries

You can now install the required libraries for model training and inference.

```bash
pip install "numpy<2"
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
conda install scipy=1.14 pandas=2.2 -c conda-forge -y
pip install numba==0.61.2
pip install timm yacs seaborn tensorboard torchinfo tifffile torcheval
conda install -c conda-forge onnx onnxruntime -y
```

# Quick Start
We provide our trained models and an example file based on our DOPC dataset.

1. Check if you have an Nvidia compatible GPU. If the following command returns `True`, you can use the CUDA-required features.
```bash
# For uv
uv run python -c "import torch; print(torch.cuda.is_available())"
```

```bash
# For conda
python -c "import torch; print(torch.cuda.is_available())"
```

2. Run inference with our pre-trained models. (Use `--device "cpu"` if you don't have a CUDA-compatible GPU.)
```bash
# For uv
uv run inference.py \
    --cfg "./trained_models/vit_3x3/dopc_bilayers/config.yml" \
    --ckpt "./trained_models/vit_3x3/dopc_bilayers/final.ckpt" \
    --files "./example_files/DOPC_conc3p_lp450_1d06ms.tif" \
    --output-folder "model_outputs" \
    --device "cuda" \
    --bc-order 4
```

```bash
# For conda
python inference.py \
    --cfg "./trained_models/vit_3x3/dopc_bilayers/config.yml" \
    --ckpt "./trained_models/vit_3x3/dopc_bilayers/final.ckpt" \
    --files "./example_files/DOPC_conc3p_lp450_1d06ms.tif" \
    --output-folder "model_outputs" \
    --device "cuda" \
    --bc-order 4
```

3. If you have a CUDA-compatible GPU and want to reproduce this specific training run, run the `train.py` script.
```bash
# For uv
uv run train.py --cfg "./trained_models/vit_3x3/dopc_bilayers/config.yml"
```

```bash
# For conda
python train.py --cfg "./trained_models/vit_3x3/dopc_bilayers/config.yml"
```

> **Warning:** Training takes quite a while! (~16 hours on a RTX 3060 Mobile laptop)

# Using the codebase

The codebase is primarily used for **model training** and **model inference**.

## Model Training

To train a model, use the `train.py` script, which handles the process of building the model, starting the simulations, and training the model.

We adopt the YACS (https://github.com/rbgirshick/yacs) configuration format, following libraries like Detectron2. This means your entire "experiment" is described within a single YAML config file, which makes reproducibility easier.

To run model training, execute the following commands depending on your selected environment management solution.

```bash
# For uv
uv run train.py --cfg "path/to/config.yml"
```

```bash
# For Conda
conda activate torch
python train.py --cfg "path/to/config.yml"
```

We provide the config files used to train the models from the paper in `imfcsvit-pytorch/trained_models`.

For example, to train the model used for evaluation of DOPC data, run the following command.

```bash
# For uv
uv run train.py --cfg "./trained_models/vit_3x3/dopc_bilayers/config.yml"
```

```bash
# For Conda
python train.py --cfg "./trained_models/vit_3x3/dopc_bilayers/config.yml"
```

> **Note** From this point onwards, we will default to the standard `python` calls for the Conda approach. To convert the commands to `uv` equivalents, simply use `uv run` instead.

Currently, you need to have an Nvidia GPU to train models, as the simulation code is written for CUDA.

As the model trains, a "workdir" will be created, which holds all the artifacts related to the training run. This includes:

- Logs of training loss
- Model checkpoints
- A dump of the YAML config file.

## Model Inference

Once a model is trained to completion, the final model will be saved in `workdir/final.ckpt`. You can execute inference (*i.e.*, using the trained model to evaluate test files) by running the following command:

```bash
python inference.py \
    --cfg "path/to/config.yml" \
    --ckpt "./workdir/final.ckpt" \
    --files "path/to/file/to/evaluate.tif" \
    --output-folder "model_outputs"
```

This will use your trained model to produce the parameter videos (defined in the `config.yml` under the `TASK.REGRESSION.TARGETS` key) for the selected file, which will be saved to the `model_outputs` folder.

In the case of our provided configuration files:
```yaml
TASK:
  REGRESSION:
    TARGETS:
    - NO_OF_PARTICLES
    - D1
    - CPS
    - PSF_SIGMA_0
```

The `inference.py` script will produce 4 parameter videos.

We include a DOPC sample in the path `./example_files/DOPC_conc3p_lp450_1d06ms.tif` for testing purposes.

By default, inference is executed on the CPU, which can be slow. If you have an Nvidia GPU, you can accelerate inference by adding in the `--device` argument.

```bash
python inference.py \
    --cfg "path/to/config.yml" \
    --ckpt "./workdir/final.ckpt" \
    --files "path/to/tiffs/image_01.tif" \
    --output-folder "model_outputs" \
    --device "cuda"
```

If you are evaluating on experimental data, it is very likely that photobleaching is present. We also include a vectorized implementation of Polynomial bleach correction, which can be activated by passing in the `--bc-order` argument with your corresponding polynomial degree.

```bash
python inference.py \
    --cfg "path/to/config.yml" \
    --ckpt "./workdir/final.ckpt" \
    --files "path/to/tiffs/image_01.tif" \
    --output-folder "model_outputs" \
    --device "cuda" \
    --bc-order 4
```

We also provide some convenience functionality via globbing. If you have a folder of TIFF files, you do not need to run the same command multiple times, instead, use the glob syntax to run inference on all TIFF files by using the glob syntax `*.tif`:

```bash
python inference.py \
    --cfg "path/to/config.yml" \
    --ckpt "./workdir/final.ckpt" \
    --files "path/to/tiffs/*.tif" \
    --output-folder "model_outputs" \
    --device "cuda" \
    --bc-order 4
```

For data analysis, a dedicated CSV file might be more convenient. You can switch from the default `tif` output format with the `--output-format` flag depending on your needs.

```bash
python inference.py \
    --cfg "path/to/config.yml" \
    --ckpt "./workdir/final.ckpt" \
    --files "path/to/tiffs/*.tif" \
    --output-folder "model_outputs" \
    --device "cuda" \
    --bc-order 4 \
    --output-format "csv"
```

> **Note** If you want both the CSV file and the individual video TIFFs, you can use `--output-format "all"` to obtain both formats simultaneously.

For more details on the different CLI arguments, run `python inference.py --help`.

## Configuration

If you want to train your own models for your own measurements, you can create your own custom config file.

Start by creating a copy of one of the model configurations.

Then, assuming you want to use the same training recipe that we used, all you need to change is the settings under the `SIMULATION` key.

```yaml
SIMULATION:
  SIM_2D_PHYSICAL:
    # Modify the constants to match your acquisition setup.
    CONSTANTS:
      FRAME_TIME: 0.00106
      MAGNIFICATION: 100
      NA: 1.5
      PIXEL_SIZE: 24
      WAVELENGTH: 583
    # For the PSF, we use a range of 0.2
    # Set the min and max according to your calibrated value.
    VARIABLES:
      MIN:
        PSF_SIGMA_0: 1.00
      MAX:
        PSF_SIGMA_0: 0.60
```

You can also modify the rest of the experimental settings to further explore the hyperparameter space.

The settings used in our provided configs are based on our reported baseline setups, and are, to the best of our ability, validated to perform well without requiring further tuning.

> **Note** Nevertheless, as emphasized, our settings aim to be general, and there are likely possible tunings that can make the final model better on your specific dataset. For example, reducing the diffusion coefficient sampling range (SIMULATION.SIM_2D.PHYSICAL.MAX.D1) if you know you will be analyzing data that never has a D value exceeding 10 um2/s.

To get a better understanding of all the different settings and what they do, you can reference the documentation and extensive comments in `imfcsvit-pytorch/imfcs_pytorch/config/defaults.py`, which explains all of the different key/value pairs.

> **Note** While we strictly focus on 2D TIRF simulations in our work, the 3D light sheet simulations from prior work is still included and supported! Just switch to `SIMULATION.TYPE` YAML key to `SIM_3D_PHYSICAL`. See the following [backwards-compatible YAML config](https://github.com/Biophysical-Fluorescence-Laboratory/fcs-videos-imfcsnet-pytorch/blob/main/configs/d_networks/model_dextran_3d.yml) as an example for 3D simulations.

# Citation
If you use this code, please cite: 
```
TODO based on paper details.
```

# Advanced
## ONNX Exporting and Integration
All models support exporting to the [Open Neural Network Exchange (ONNX)](https://onnx.ai/) format for integration into other systems without the need for a Python runtime or a heavy PyTorch installation.

To export a model, simply run:
```bash
python onnx_export.py \
    --cfg "path/to/config.yml" \
    --ckpt "./workdir/final.ckpt" \
    --out "./export.onnx"
```

For example, to export the provided, pretrained 3x3 ViT model:
```bash
python onnx_export.py \
    --cfg "./trained_models/vit_3x3/dopc_bilayers/config.yml" \
    --ckpt "./trained_models/vit_3x3/dopc_bilayers/final.ckpt" \
    --out "./dopc_3x3.onnx"
```

> **Note** To ensure our models are completely standalone, any preprocessing and transformations used during inference will be baked into the exported `.onnx` model. This means the resulting `.onnx` file is entirely self-contained, and thus easy to use without requiring reimplementation of the Python processing steps.

The resulting `.onnx` file can then be integrated into other programs (regardless or programming language) for fast and efficient inference. A minimal, self-contained Python example of ONNX inference is provided in the `onnx-inference` folder. See the corresponding `README.md` file for more details.

## Using Your Own Dark Noise Samples
While we provide dark noise files corresponding to distributions we obtain on the EMCCDs of the instruments discussed in this work, we provide the utilities to generate your own probability mass function (PMF) sample.

> **Note** Noise sampling takes a long measured dark noise video and extracts the distribution of pixel values. During the data augmentation phase, we sample noise values through inverse transform sampling.

Record a dark image on your experimental setup. We recommend 100,000 frames just to get robust statistics.

Then, use the provided utility to generate a corresponding PMF file, which is saved as an `.npy` file.

```shell
python imfcs_pytorch/utils/dark_image.py \
    --files path/to/dark_image.tif \
    --out corrected_pmf.npy
```

Then, modify the configuration `.yml` file to point to the generated PMF file:
```
TRANSFORMS:
  TRAIN:
    NOISE:
      EMCCD:
        PMF_FILE: "corrected_pmf.npy"
```

The code will then handle the noise sampling during training.
