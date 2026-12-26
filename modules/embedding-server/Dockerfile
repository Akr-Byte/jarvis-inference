FROM python:3.12-slim
ARG EMBEDDING_ENGINE=onnx
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    case "$EMBEDDING_ENGINE" in \
      onnx) pip install --no-cache-dir 'onnxruntime>=1.20,<2' ;; \
      openvino) pip install --no-cache-dir 'openvino>=2024.4,<2027' ;; \
      *) exit 1 ;; \
    esac
COPY app.py .
USER 10001
EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
