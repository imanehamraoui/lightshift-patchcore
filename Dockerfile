# I8 : un seul conteneur pour l'API FastAPI et l'interface web (servie par l'API)
#   docker compose up --build      puis      http://localhost:8000
# Version CPU de torch (image plus legere) ; les poids de WideResNet-50 sont telecharges
# pendant la construction, pour que le conteneur demarre sans Internet.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/opt/torch \
    LIGHTSHIFT_DONNEES=/app/data/MVTecAD \
    LIGHTSHIFT_MODELES=/app/modeles \
    LIGHTSHIFT_RESULTATS=/app/results

WORKDIR /app

# 1. Dependances (couche mise en cache tant que requirements.txt ne change pas)
COPY requirements.txt .
RUN pip install $(grep -E "^(torch|torchvision)==" requirements.txt) --index-url https://download.pytorch.org/whl/cpu \
 && grep -v -E "^(torch|torchvision|pytest)==" requirements.txt > /tmp/req.txt \
 && pip install -r /tmp/req.txt \
 && python -c "import torchvision; torchvision.models.wide_resnet50_2(weights='DEFAULT')"

# 2. Code, interface et resultats (les images et les banques ne sont pas dans l'image)
COPY src/ src/
COPY api/ api/
COPY app/ app/
COPY results/ results/

# 3. Utilisateur sans droits d'administration ; modeles/ recoit les banques construites au premier appel
RUN useradd --create-home --uid 1000 lightshift \
 && mkdir -p /app/modeles /app/data/MVTecAD \
 && chown -R lightshift:lightshift /app/modeles \
 && chmod -R a+rX /opt/torch
USER lightshift

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=8)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
