#!/bin/sh
set -e
export OLLAMA_HOST="${OLLAMA_HOST:-http://ollama:11434}"
MODEL="${OLLAMA_MODEL:-qwen2.5:3b}"
echo "Waiting for Ollama at ${OLLAMA_HOST}..."
i=0
until ollama list >/dev/null 2>&1; do
  i=$((i + 1))
  if [ "$i" -gt 60 ]; then
    echo "Ollama did not become ready in time"
    exit 1
  fi
  sleep 2
done
echo "Pulling model ${MODEL} (first boot can take several minutes)..."
ollama pull "$MODEL"
echo "Model ready."
