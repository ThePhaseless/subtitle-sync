# Not 3.15 yet: onnxruntime has no wheel for it.
FROM python:3.14-slim-trixie@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg libvulkan1 mesa-vulkan-drivers tini \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /
RUN pip install --no-cache-dir -r /requirements.txt
# onnxruntime sends usage events to Microsoft unless told not to.
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 ORT_DISABLE_TELEMETRY=1
COPY app /app
USER 1000:1000
EXPOSE 8080
# As PID 1, Python would ignore SIGTERM and leave killed ffmpeg processes as zombies.
ENTRYPOINT ["tini", "--"]
CMD ["python", "/app/server.py"]
