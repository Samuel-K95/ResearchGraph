FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY research_agent ./research_agent
COPY api ./api
COPY eval ./eval
COPY main.py run_demo.py ./

ENV PYTHONPATH=/app
ENV DATABASE_URL=postgresql+psycopg://research:research@db:5432/researchgraph
ENV OLLAMA_BASE_URL=http://ollama:11434
ENV OLLAMA_MODEL=qwen2.5:3b
ENV OLLAMA_TIMEOUT=none

EXPOSE 8000
CMD ["uvicorn", "api.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
