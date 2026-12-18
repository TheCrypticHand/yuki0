# CUDA libraries come from the PyTorch wheel. The host (or RunPod / Vast GPU)
# needs a driver that supports CUDA 12.4. An RTX 2080 Super with a current
# driver does. Build a CPU image with:
#   docker build --build-arg LM_TORCH_CHANNEL=cpu --build-arg INSTALL_BNB=0 -t local-lm .
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml requirements.txt README.md LICENSE ./
COPY lmkit ./lmkit
COPY from_scratch ./from_scratch
COPY open_base ./open_base
COPY examples ./examples

ARG LM_TORCH_CHANNEL=cu124
ARG INSTALL_BNB=1
RUN python -m pip install --upgrade pip \
    && if [ "$LM_TORCH_CHANNEL" = "cpu" ]; then \
         python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu; \
       elif [ "$LM_TORCH_CHANNEL" = "default" ]; then \
         python -m pip install --no-cache-dir torch; \
       else \
         python -m pip install --no-cache-dir torch --index-url "https://download.pytorch.org/whl/${LM_TORCH_CHANNEL}"; \
       fi \
    && if [ "$INSTALL_BNB" = "1" ]; then \
         python -m pip install --no-cache-dir -r requirements.txt; \
       else \
         grep -vi '^bitsandbytes' requirements.txt > /tmp/requirements-nobnb.txt \
         && python -m pip install --no-cache-dir -r /tmp/requirements-nobnb.txt \
         && rm /tmp/requirements-nobnb.txt; \
       fi \
    && python -m pip install --no-cache-dir --no-deps -e .

CMD ["python", "-m", "lmkit.hardware"]
