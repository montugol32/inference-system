# ── Base image ────────────────────────────────────────────────────────────────
# python:3.11-slim is small but still has pip and a working libc.
# We need slim, not alpine — llama-cpp-python's C++ compile fails on musl libc.
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1

# ── Build tools ───────────────────────────────────────────────────────────────
# llama-cpp-python==0.2.90 has no pre-built wheel for linux/amd64 by default.
# It compiles llama.cpp from source during pip install.
# Without build-essential + cmake the install will fail with a compiler error.
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
# ml_service.py imports:
#   proto.ml_service.ml_service_pb2   → needs proto/ as a subdirectory here
#   llm.inference_engine               → needs llm/ as a subdirectory here
# So /app mirrors the contents of your ml/ directory, not the whole repo.
WORKDIR /app

# ── Dependencies ──────────────────────────────────────────────────────────────
# Copy requirements first so Docker caches this layer.
# If only source files change, pip install is skipped on rebuild — much faster.
COPY ml/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application source ────────────────────────────────────────────────────────
COPY ml/ml_service.py .
COPY ml/llm/ ./llm/
COPY ml/proto/ ./proto/

# ── Proto package markers ─────────────────────────────────────────────────────
# proto/ and proto/ml_service/ are not in your file listing, meaning they
# may lack __init__.py files. Python 3.3+ namespace packages sometimes work
# without them, but inside a container the import can silently fail.
# This guarantees they are proper packages with zero risk.
RUN touch proto/__init__.py proto/ml_service/__init__.py

# ── Model volume ──────────────────────────────────────────────────────────────
# The GGUF model is NOT baked into the image — it would make the image 700MB+
# and force a full rebuild on every model change.
# Instead it is mounted at runtime via docker-compose:
#   volumes:
#     - ./ml/models:/models:ro
# The --model arg in docker-compose points here.

EXPOSE 50060

# ── Default command ───────────────────────────────────────────────────────────
# docker-compose overrides this with explicit --model, --threads, --port args.
# This default is a fallback for running the container directly.
CMD ["python", "ml_service.py", \
     "--port", "50060", \
     "--model", "/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf", \
     "--threads", "4"]
