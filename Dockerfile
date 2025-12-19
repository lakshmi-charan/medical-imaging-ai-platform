FROM python:3.11-slim

WORKDIR /app

# System deps (Pillow/OpenCV often need these)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
  && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better layer caching
COPY requirements.txt .

# Install deps (CPU torch will be pulled from PyPI for linux)
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# Copy app code + model artifact
COPY api ./api
COPY src ./src
COPY artifacts ./artifacts

EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
