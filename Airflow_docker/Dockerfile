FROM python:3.12-slim
ENV AIRFLOW_HOME=/root/airflow
RUN apt-get update && apt-get install -y \
        curl \
        build-essential \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip setuptools wheel \
    && AIRFLOW_VERSION=3.1.2 \
    && PYTHON_VERSION="$(python --version | cut -d ' ' -f 2 | cut -d '.' -f 1,2)" \
    && CONSTRAINT_URL="https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-${PYTHON_VERSION}.txt" \
    && pip install "apache-airflow==${AIRFLOW_VERSION}" --constraint "${CONSTRAINT_URL}" \
    && pip install mlflow==3.5.0 \
    && mkdir -p /root/airflow \
    && mkdir -p /root/airflow/dags
COPY dags/ /root/airflow/dags/
COPY data/ /root/airflow/dags/
ENV AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_ALL_ADMINS=True
EXPOSE 8080
CMD ["airflow", "standalone"]