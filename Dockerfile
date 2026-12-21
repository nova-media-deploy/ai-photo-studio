# AI Professional Photo Studio — CPU-only inference (ONNX Runtime + OpenCV)
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PS_MODEL_DIR=/app/models \
    PS_STORE_DIR=/tmp/ps_studio \
    PS_ORT_THREADS=1 \
    PS_JOB_WORKERS=1 \
    PS_STORE_TTL=7200 \
    PS_STORE_MAX=120 \
    PS_MODELS=yunet,u2netp,modnet,realesr,migan \
    PS_WORK_MAX_PIXELS=3000000 \
    PS_UPSCALE_MAX_2X=500000 \
    PS_UPSCALE_MAX_4X=200000

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY app.zip /tmp/app.zip
RUN python -c "import zipfile; zipfile.ZipFile('/tmp/app.zip').extractall('/app')" && rm /tmp/app.zip

RUN pip install --no-cache-dir -r /app/requirements.txt

# Fetch the real ONNX models at build time so the first request is fast.
RUN cd /app && python -m server.download_models

RUN chmod -R a+rX /app && mkdir -p /tmp/ps_studio && chmod 777 /tmp/ps_studio

EXPOSE 7860
CMD python -m uvicorn server.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --timeout-keep-alive 75
