FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FLOWCHART_MODEL_DIR=/models \
    HF_HOME=/models/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y tesseract-ocr tesseract-ocr-eng libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home flowchart \
    && install -d -o flowchart -g flowchart /models

COPY requirements-api.txt requirements-runtime.txt requirements-ocr.txt ./
COPY notebooks/ocr_engines/requirements-vlm.txt notebooks/ocr_engines/
# Use CPU wheels on both Linux architectures to avoid shipping CUDA with a local CPU service.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchvision==0.25.0 \
    && python -m pip install -r requirements-api.txt -r requirements-ocr.txt \
    && python -m pip check

ENV HF_DEACTIVATE_ASYNC_LOAD=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

COPY app app
COPY notebooks notebooks
COPY web web
COPY --chown=flowchart:flowchart data data
COPY docker/start.sh /usr/local/bin/start-flowchart
USER flowchart
EXPOSE 8000
ENTRYPOINT ["/bin/sh", "/usr/local/bin/start-flowchart"]
