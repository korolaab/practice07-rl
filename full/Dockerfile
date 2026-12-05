# Practice 7 trial: GRPO + LoRA on Gemma 4 E2B with Unsloth
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 HF_HOME=/work/hf_cache PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential curl && rm -rf /var/lib/apt/lists/*
RUN pip install -U uv && uv pip install --system "torch==2.8.0" "triton>=3.4.0" torchvision bitsandbytes unsloth unsloth_zoo \
 && uv pip install --system --upgrade --no-deps "transformers>=5.5.0,<5.16" "tokenizers>=0.22.0,<=0.23.0" "trl>=0.28.0" unsloth unsloth_zoo \
 && uv pip install --system "huggingface_hub>=1.5.0,<2.0" timm scikit-learn pandas matplotlib requests
WORKDIR /work
