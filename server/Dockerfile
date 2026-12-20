FROM python:3.12-slim

# ffmpeg decodes uploaded videos; OpenCV needs libGL and GLib.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

ARG GNM_COMMIT=90ba15b0d4ab97c32414a363463f66e8e9215b18
RUN uv pip install --system --no-cache \
        "google-gnm[predict] @ git+https://github.com/google/GNM@${GNM_COMMIT}" \
        "jax[cuda12]==0.12.1" \
        "fastapi==0.168.3" "uvicorn[standard]==0.58.0" "python-multipart==0.0.37"

WORKDIR /workspace
COPY gnm_fit.py gnm_server.py ./

# The models download to /cache on first start. Mount a volume there to keep them.
ENV XDG_CACHE_HOME=/cache \
    OUTPUT_DIR=/workspace/output \
    MOCK_MODE=0 \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    TF_CPP_MIN_LOG_LEVEL=2
EXPOSE 8002
CMD ["uvicorn", "gnm_server:app", "--host", "0.0.0.0", "--port", "8002"]
