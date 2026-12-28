FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime@sha256:b85566342b86d13a67712e9315d40cdc2dad7f8d86df1aff3831f80835edbcca

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN python -m pip install --no-cache-dir --target /app einops==0.8.1 numpy==2.3.1
COPY rover ./rover
RUN python -c 'from rover.data import load_data; from rover.model import RoverWorldModel; load_data("cpu")'
CMD ["python", "-m", "rover", "--device", "cuda", "--output", "/data"]
