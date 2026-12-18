#!/usr/bin/env bash
export PYTHONPATH="/home/mowen/rc/python_vendor:${PYTHONPATH:-}"
export RC_OCR_MODELS_ROOT=/home/mowen/rc/ocr_models/whl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ -r /home/mowen/.config/rc/xunfei.env ]]; then
    source /home/mowen/.config/rc/xunfei.env
fi

export RC_TTS_ENABLED="${RC_TTS_ENABLED:-0}"
