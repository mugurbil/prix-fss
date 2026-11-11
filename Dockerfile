# Multi-host runtime image for PriX (GPU by default; pass --build-arg JAX_EXTRAS= for CPU).
#
# Standard build (mount a pre-warmed XLA cache or empty writable cache dir at runtime):
#   docker build -t prix:gpu .
#
# Pre-warmed image build (bakes /opt/prix/xla_cache from a host directory into the image):
#   docker build --target cached --build-context xla_cache=./xla_cache -t prix:gpu-cached .

ARG BASE_IMAGE=python:3.12-slim
ARG JAX_EXTRAS=cuda12

FROM ${BASE_IMAGE} AS base

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
        ca-certificates \
        openssl \
    && rm -rf /var/lib/apt/lists/*

# Leave PRIX_BIND_HOST unset globally so single-host loopback prix.run works;
# pass -e PRIX_BIND_HOST=0.0.0.0 at docker run time for multi-host cloud VMs.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async \
    JAX_COMPILATION_CACHE_DIR=/opt/prix/xla_cache \
    JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 \
    PRIX_COMPILE_LOCK=1

WORKDIR /app
COPY . /app

ARG JAX_EXTRAS
RUN if [ -n "${JAX_EXTRAS}" ]; then \
        pip install --no-cache-dir "jax[${JAX_EXTRAS}]>=0.4.30"; \
    fi && \
    pip install --no-cache-dir -e . && \
    python3 -c "from prix.random import _get_aes_lib; _get_aes_lib()"

RUN useradd -m -u 1000 -s /bin/bash prix && \
    mkdir -p /opt/prix/xla_cache && \
    chown -R prix:prix /opt/prix

FROM base AS cached
COPY --chown=prix:prix --from=xla_cache / /opt/prix/xla_cache
USER prix
WORKDIR /app
CMD ["python3", "-c", "import prix; print(prix.__version__)"]

# Final default stage: builds with plain `docker build .` (no xla_cache context needed).
FROM base AS runtime
USER prix
WORKDIR /app
CMD ["python3", "-c", "import prix; print(prix.__version__)"]
