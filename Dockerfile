FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    INFERENCE_BACKEND=openvino \
    OPENVINO_MODEL_DIR=/app/models/openvino_ir \
    TOKENIZER_PATH=/app/models/openvino_ir \
    OPENVINO_DEVICE=CPU \
    OPENVINO_PERFORMANCE_HINT=LATENCY

WORKDIR /app

# Non-root security hardening
RUN useradd --create-home --shell /usr/sbin/nologin appuser

COPY requirements-prod-ov.txt .
RUN pip install --no-cache-dir -r requirements-prod-ov.txt

COPY app/ ./app/
# Expect pre-exported OpenVINO IR + tokenizer mounted or copied into /app/models/openvino_ir
COPY models/ ./models/

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
