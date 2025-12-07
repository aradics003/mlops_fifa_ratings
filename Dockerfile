FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py FIFA23_official_data.csv constants.py MLModel.py utils.py ./
COPY mlruns /app/mlruns
ENV MLFLOW_TRACKING_URI="file:/app/mlruns"
ENV PYTHONUNBUFFERED=1
RUN chmod -R 777 /app/mlruns
RUN export MLFLOW_SKIP_HOST_VALIDATION=true
EXPOSE 5102
CMD ["bash", "-c", "mlflow server --host 0.0.0.0 --port 5102 --backend-store-uri file:/app/mlruns --default-artifact-root /app/mlruns --allowed-hosts 127.0.0.1:5102,host.docker.internal:5102,localhost:5102 & python app.py "]
