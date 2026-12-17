# Qwen3-ASR OpenVINO CPU inference image.
FROM python:3.12-slim AS builder
RUN python -m pip install --no-cache-dir --index-url https://pypi.tuna.tsinghua.edu.cn/simple --upgrade pip && \
    python -m pip install --no-cache-dir --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
        numpy==2.4.6 \
        onnxruntime==1.32.0 \
        openvino==2026.4.1 \
        soundfile==0.14.0

FROM python:3.12-slim
RUN sed -i 's|http://deb.debian.org/debian-security|https://mirrors.tuna.tsinghua.edu.cn/debian-security|g; s|http://deb.debian.org/debian|https://mirrors.tuna.tsinghua.edu.cn/debian|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends \
        libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -r -u 10001 -m asr

COPY --from=builder /usr/local/lib/python3.12/site-packages \
                    /usr/local/lib/python3.12/site-packages
WORKDIR /app
COPY --chown=asr:asr app/*.py app/*.npy ./

ENV ASR_BASE=/app \
    ASR_MODELS=/app/models \
    ASR_MODEL=/app/models \
    ASR_MODEL_ID=qwen3-asr-0.6b-ov \
    ASR_PORT=18104 \
    ASR_THREADS=4 \
    ASR_ENC_THREADS=8 \
    ASR_SEG=25 \
    ASR_MAX_BATCH=4 \
    ASR_MAX_CONC=4 \
    ASR_MAX_AUDIO_S=300 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=4

USER asr
EXPOSE 18104
CMD ["python", "-u", "asr_ov_server.py"]