FROM python:3.11

WORKDIR /app
COPY requirements.txt /app
COPY grammars /app/grammars
COPY scripts/ /app
COPY ai_settings.yaml /app/ai_settings.yaml

RUN pip install -r requirements.txt

# CLI agent by default; override for UI: python web/app.py
CMD ["python", "main.py"]
