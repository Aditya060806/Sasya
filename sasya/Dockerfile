# Sasya backend — FastAPI + (optional) EfficientNet-B4 disease CV.
# Works on Hugging Face Spaces (Docker), Render, Railway, Fly.io — anything that runs
# a container and injects $PORT. CPU-only torch keeps the image reasonable.
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/tmp/hf \
    PORT=7860

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch (far smaller than the CUDA build) so leaf-disease CV runs anywhere.
RUN pip install --no-cache-dir torch==2.2.2 torchvision==0.17.2 \
      --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt pillow

COPY . .

EXPOSE 7860

# If MODEL_URL is set, download the EfficientNet-B4 checkpoint at startup (weights are
# not in git). If not set, the disease scanner reports "not enabled" and everything else
# (risk, recommend, economics, advisory, chat) keeps working.
CMD ["sh", "-c", "if [ -n \"$MODEL_URL\" ]; then mkdir -p models && curl -fL -o models/efficientnet_b4_plantvillage.pth \"$MODEL_URL\" || echo 'model download failed - CV disabled'; fi; exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
