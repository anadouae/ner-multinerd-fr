# Image CPU de l'API NER. Les poids restent hors de l'image : ils sont montes.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV NER_HOTE=0.0.0.0
ENV NER_PORT=8000
ENV NER_MODELE=v3
ENV NER_POIDS=/poids
ENV NER_JOURNAL=/tmp/journal_requetes.jsonl

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY app.py labels.py prepare.py data.py graine.py v2_finetune.py v3_crf.py en_tete.py ./
COPY deploiement ./deploiement

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "deploiement.api:app", "--host", "0.0.0.0", "--port", "8000"]
