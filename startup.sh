#!/bin/bash

echo "=== PhotoBook Service Startup ==="
echo "Timestamp: $(date)"
echo "Python version: $(python --version)"
echo "Working directory: $(pwd)"
echo "Available memory: $(free -h 2>/dev/null || echo 'Memory info not available')"
echo "Environment PORT: ${PORT:-8080}"

echo "=== Running startup tests ==="
python test_startup.py
if [ $? -ne 0 ]; then
    echo "Startup tests failed, but continuing anyway..."
fi

echo "=== Starting uvicorn server ==="
exec uvicorn Photobook_service:app --host 0.0.0.0 --port ${PORT:-8080} --log-level info --timeout-keep-alive 300
