# ---- Builder Stage ----
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# requirements.txt önce kopyalanıyor → layer cache kullanılır
COPY requirements.txt .

# pip cache klasörü belirleniyor, binary wheel tercih ediliyor
RUN pip install --cache-dir=/root/.cache/pip --prefer-binary -r requirements.txt

# ---- Final Stage ----
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Builder’dan kurulu paketler kopyalanıyor
COPY --from=builder /usr/local /usr/local

# Uygulama kodu kopyalanıyor
COPY . /app

EXPOSE 8000

# Prod için gunicorn
CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "2"]