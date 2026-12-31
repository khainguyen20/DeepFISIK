# Installation

[All guides](README.md) · [Troubleshooting](troubleshooting.md)

Choose an environment for the computer you are using. A CPU is enough for the demo and for inference with a GPU-trained model. A GPU is useful for longer training runs. Both environments use the same package, commands, graph formats and model files.

## Get the source

Install Git and either Conda or Python 3.11. Open a terminal and run these commands once.

```bash
git clone --depth 1 https://github.com/khainguyen20/DeepFISIK.git
cd DeepFISIK
```

If you already have a checkout, open a terminal in the folder containing `pyproject.toml`. A shallow clone skips large historical files.

## Choose one environment

### CPU with Conda

This is the simplest route on Linux without an NVIDIA GPU.

```bash
conda env create -f environment-cpu.yml
conda activate deepfisik-cpu
python -m pip install -e .
```

### NVIDIA GPU with Conda

The [GPU environment](../environment-gpu.yml) selects PyTorch 2.8 with CUDA 12.6. Use it on Linux with a compatible NVIDIA driver. Check device visibility on the machine or compute node that will run the command. For a different build, use the [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/#v280) and install DeepFISIK in that environment.

```bash
conda env create -f environment-gpu.yml
conda activate deepfisik-gpu
python -m pip install -e .
```

### CPU with Python and pip

For a Linux shell with Python 3.11, you can use a virtual environment instead of Conda.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install torch-geometric==2.6.1 numpy==1.26.4 pandas==2.2.3 scipy==1.13.1 scikit-learn==1.5.2
python -m pip install -e .
```

The examples target Linux. The training code uses POSIX file locking. On Windows, use a Linux environment such as WSL. On macOS, install the standard macOS PyTorch wheel for your Python version. The documented checks used Linux.

## Check the installation

```bash
deepfisik doctor
deepfisik demo
```

The first command prints package versions, visible CUDA devices and the size of one example graph. Zero GPUs is expected on a CPU machine. The second command always runs on CPU. It writes the outputs described in the [quickstart](../README.md#try-the-demo). Allow extra time for the first PyTorch import.

For other commands use `--device cpu`, `--device cuda` or the default `--device auto`. Auto selects CUDA when PyTorch reports an available GPU, otherwise CPU. See [computing](computing.md) for multiple GPUs and [prediction](prediction.md) to move a trained model between machines.

## Optional notebooks

```bash
python -m pip install -e '.[notebooks]'
python -m jupyter lab
```

Select the kernel for your active environment and open [01_quickstart.ipynb](../notebooks/01_quickstart.ipynb). The notebooks can run independently.

## Next session

Activate the same environment before running a command. With Conda use `conda activate deepfisik-cpu` or `conda activate deepfisik-gpu`. With the virtual environment use `source .venv/bin/activate`. Keep the checkout in place for an editable installation.
