# ════════════════════════════════════════════════════════════════════════════════
# PneumoScan AI — Dockerfile multi-stage
# Master 2 IABD — Arvin Lauris Gildas Efoe AMEKOUDJI
# ════════════════════════════════════════════════════════════════════════════════

# ── Stage 1 : système de base ──────────────────────────────────────────────────
FROM python:3.11-slim AS base

# Pas de bytecode .pyc, logs non bufferisés, pip silencieux
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Bibliothèques système requises par OpenCV et TensorFlow
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender-dev \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── Stage 2 : installation des dépendances Python ─────────────────────────────
FROM base AS deps

WORKDIR /install

COPY requirements.txt .

# Installer dans un répertoire dédié (isolation propre)
RUN pip install --upgrade pip && \
    pip install --prefix=/install/packages -r requirements.txt

# ── Stage 3 : image finale minimale ───────────────────────────────────────────
FROM base AS final

WORKDIR /app

# Copier les packages installés depuis le stage deps
COPY --from=deps /install/packages /usr/local

# Copier le code source de l'application
COPY app.py        ./app.py
COPY templates/    ./templates/
COPY static/       ./static/

# Créer les dossiers de données (models monté en volume, uploads en tmpfs)
RUN mkdir -p /app/models /app/uploads && \
    chmod 755 /app/models /app/uploads

# ── Sécurité : utilisateur non-root ───────────────────────────────────────────
RUN groupadd --system pneumoscan && \
    useradd  --system --gid pneumoscan --no-create-home pneumoscan && \
    chown -R pneumoscan:pneumoscan /app

USER pneumoscan

# ── Configuration runtime ──────────────────────────────────────────────────────
EXPOSE 5000

ENV FLASK_ENV=production \
    MODEL_PATH=/app/models/chest_xray_model.keras \
    METADATA_PATH=/app/models/model_metadata.json \
    PYTHONPATH=/app

# ── Health check ───────────────────────────────────────────────────────────────
# start-period long car TensorFlow prend ~15s à charger le modèle
HEALTHCHECK \
    --interval=30s \
    --timeout=10s \
    --start-period=30s \
    --retries=3 \
    CMD curl -sf http://localhost:5000/api/status || exit 1

# ── Démarrage production via Gunicorn ─────────────────────────────────────────
CMD ["gunicorn", \
     "--bind",           "0.0.0.0:5000", \
     "--workers",        "2", \
     "--threads",        "2", \
     "--timeout",        "120", \
     "--keep-alive",     "5", \
     "--log-level",      "info", \
     "--access-logfile", "-", \
     "--error-logfile",  "-", \
     "app:app"]
