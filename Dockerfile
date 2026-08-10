FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt requirements-llama.txt requirements-optional.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -r requirements-llama.txt || true

COPY grammars ./grammars
COPY scripts ./scripts
COPY ai_settings.yaml ./ai_settings.yaml
COPY .env.template ./.env
COPY run_ui.py install.py ./

RUN mkdir -p models outputs auto_gpt_workspace

# Default: CLI. Override for UI: python run_ui.py
ENV PYTHONUNBUFFERED=1
CMD ["python", "scripts/main.py"]
