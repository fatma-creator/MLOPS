#!/bin/bash
cd "$(dirname "$0")"
source venv/bin/activate
nohup mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000 > mlflow_ui.log 2>&1 &
echo "MLflow UI : http://127.0.0.1:5000 (logs : mlflow_ui.log)"
