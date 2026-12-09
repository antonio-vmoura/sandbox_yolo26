# Official NVIDIA image with CUDA 12.1 and Ubuntu 22.04
FROM nvidia/cuda:12.1.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies and Python 3.11
RUN apt-get update && apt-get install -y \
    software-properties-common \
    wget \
    git \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y \
    python3.11 \
    python3.11-dev \
    python3.11-venv \
    python3.11-distutils \
    && rm -rf /var/lib/apt/lists/*

# Install pip
RUN wget https://bootstrap.pypa.io/get-pip.py && \
    python3.11 get-pip.py && \
    rm get-pip.py

RUN ln -s /usr/bin/python3.11 /usr/bin/python

WORKDIR /workspace

# Install PyTorch (CUDA 12.1) and Ultralytics (YOLO) + Jupyter for the notebooks.
# Every version is pinned to the one used in the study (reproducibility):
# - torch/torchvision/torchaudio: kernels and determinism vary between versions;
# - ultralytics: the Tuner (HPO), the training defaults and the format of the
#   checkpoints change between versions, and the Phase 3 checkpoint (hpo_state.json)
#   refuses to resume a search under another version;
# - pandas: used by the analysis notebooks (not a dependency of ultralytics).
RUN pip install --upgrade pip && \
    pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
        --index-url https://download.pytorch.org/whl/cu121 && \
    pip install ultralytics==8.4.21 pandas==3.0.1 jupyterlab

# Copy the code into the container
COPY . /workspace

CMD ["/bin/bash"]