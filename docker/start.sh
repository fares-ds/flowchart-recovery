#!/bin/sh
set -eu
echo 'Preparing local OCR models. The first start downloads the weights into the models volume.'
python -m app.download_models
echo 'Starting the flowchart API and web editor.'
export HF_HUB_OFFLINE=1
exec python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
