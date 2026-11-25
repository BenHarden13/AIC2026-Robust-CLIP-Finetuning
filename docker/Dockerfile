# AIC2026 复现环境（仅环境；不含数据、模型、代码）
#
# 版本锁定：
#   python 3.11 / cuda 11.8 / torch 2.6.0+cu118 / torchvision 0.21.0+cu118
#   numpy 1.26.4 / pillow 10.4.0
#
# 约定：运行期把交付包挂到 /work（只读）、官方 test.zip 挂到 /data/test.zip（只读）、
#      输出目录挂到 /out（可写）。镜像内不含任何赛事数据或权重。
FROM python:3.11-slim-bookworm

# 不在镜像里留 pip 缓存与 .pyc，体积直接省几百 MB
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=8

# torch 运行期只需要 libgomp1；CUDA/cuDNN 由 cu118 wheel 自带，无需装 CUDA toolkit，
# 也不需要在镜像构建阶段有 GPU。
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# 逐条锁版本；+cu118 只存在于 pytorch 源，因此用 extra-index-url 而不是替换默认源
RUN python -m pip install \
      --extra-index-url https://download.pytorch.org/whl/cu118 \
      torch==2.6.0+cu118 \
      torchvision==0.21.0+cu118 \
      numpy==1.26.4 \
      Pillow==10.4.0

# 构建期断言：版本不对就让 build 直接失败，避免交付一个"看着像"的环境
RUN python - <<'PY'
import torch, torchvision, numpy, PIL
assert torch.__version__.startswith('2.6.0'), torch.__version__
assert torchvision.__version__.startswith('0.21.0'), torchvision.__version__
assert numpy.__version__ == '1.26.4', numpy.__version__
assert PIL.__version__ == '10.4.0', PIL.__version__
print('ENV_OK', torch.__version__, torchvision.__version__, numpy.__version__, PIL.__version__)
PY

WORKDIR /work

# 默认动作：打印版本与 GPU 可用性，便于复核方先确认环境
CMD ["python", "-c", "import torch;print('torch',torch.__version__);print('cuda_available',torch.cuda.is_available());print('device',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"]
