#!/bin/bash
# Quick start script for Sentry - Road Damage Detection API

echo "�️ Starting Sentry - Road Damage Detection..."
echo "📚 Swagger Docs: http://localhost:8000/docs"
echo "================================================"

cd "$(dirname "$0")"
python3 -m uvicorn api.main:app --host 0.0.0.0 --port 8000
