# emil training image — cu130-nightly (the runbook's proven arm64/sm_121 base)
# plus trainer deps and the compiled Mamba kernels Nemotron's remote code
# hard-requires (its modeling_nemotron_h.py raises ImportError without mamba_ssm;
# MAMBA_SKIP_CUDA_BUILD is not enough — the package __init__ imports the compiled
# selective_scan_cuda extension unconditionally).
#
#   docker build -t emil-train -f train/Dockerfile train/
#   TRAIN_IMAGE=emil-train ./train/sft_lora.sh ...
#
# Both packages' setup.py hardcode a Jetson gencode list on aarch64 (starting at
# sm_53, which CUDA 13 REMOVED -> "nvcc fatal: Unsupported gpu architecture
# 'compute_53'") and ignore TORCH_CUDA_ARCH_LIST. So: fetch the sdist, rewrite
# every gencode to sm_120 (sm_121 is binary-compatible; dupes are harmless and
# the single-arch build is much faster), then build from the patched tree.
FROM vllm/vllm-openai:cu130-nightly

ENV MAMBA_FORCE_BUILD=TRUE CAUSAL_CONV1D_FORCE_BUILD=TRUE

RUN pip install --no-cache-dir 'peft>=0.11' 'trl>=0.9' 'datasets>=2.19' 'accelerate>=0.30'

RUN set -e; \
    pip download --no-deps --no-build-isolation --no-binary :all: 'causal-conv1d==1.5.2' -d /tmp/src; \
    cd /tmp/src && tar xf causal_conv1d-*.tar.gz && cd causal_conv1d-*/; \
    sed -i -E 's/compute_(53|62|70|72|80|87|90|100)/compute_120/g; s/code=sm_(53|62|70|72|80|87|90|100)/code=sm_120/g' setup.py; \
    MAX_JOBS=16 pip install --no-cache-dir --no-build-isolation .; \
    rm -rf /tmp/src

# mamba-ssm 2.2.5 (the commonly-pinned version) does NOT build on CUDA 13 — its
# selective_scan sources use CUB APIs (cub::LaneId, CTA_SYNC) that CCCL removed.
# 2.3.2.post1 knows sm_120/121 natively and compiles clean; no sed needed.
RUN MAX_JOBS=16 pip install --no-cache-dir --no-build-isolation 'mamba-ssm==2.3.2.post1'

# import must succeed WITHOUT a GPU at build time (kernels load lazily)
RUN python3 -c "import mamba_ssm, causal_conv1d; print('mamba_ssm', mamba_ssm.__version__)"
