**Overview**
- **Project**: A small ML service that trains and serves an XGBoost model for predicting FIFA player `Overall` rating from FIFA23 data.
- **Three main components** :
  - **ML service**: a Docker image that runs an MLflow tracking server and a Flask API app (training + inference) together.
  - **Airflow orchestration**: a separate Docker image (`Airflow_docker`) that runs DAGs to schedule model training in MLflow.
  - **Monitoring**: a Streamlit + Evidently app container (`Monitoring_docker`) that provides basic dataset inspection and upload-driven monitoring reports.
- **What to ignore**: `artifacts/`, `mlartifacts/`, `mlruns/`, `testing.py`, and `train_pipeline.ipynb` — they are not required to run the system or the DAGs.

**Architecture**
- **ML container (single image)**: built from `Dockerfile` at the project root. It starts an MLflow server on port `5102` and the Flask app on port `8080` inside the container. The Flask app (`app.py`) uses MLflow to log runs and to register model versions under the model name `FIFA Rating model`.
- **Airflow container**: built from `Airflow_docker/Dockerfile`. It runs two DAGs (`Airflow_docker/dags/`) that call the Flask `train` endpoint and interact with MLflow to compare metrics and transition model versions.
- **Monitoring container**: built from `Monitoring_docker/Dockerfile`. It runs a Streamlit app (`Monitoring_docker/app.py`) that loads train/test CSVs and provides a simple upload UI for inference/test datasets and Evidently checks.

**Ports & networking (how services are reachable)**
- **ML service (Flask API)**: listens on `0.0.0.0:8080` inside the ML container. Publish to the host (e.g., `-p 8080:8080`) when running the container so other containers or the host can reach it.
- **MLflow tracking server / UI**: listens on container port `5102`. Publish to the host (e.g., `-p 5102:5102`). The ML container runs both MLflow and the Flask API; the app sets the MLflow tracking URI to `http://127.0.0.1:5102` inside the container.
- **Airflow web UI**: Airflow exposes port `8080` inside its container. Because the ML container commonly uses host `8080`, map Airflow to a different host port (e.g., `-p 8081:8080`).
- **Monitoring UI (Streamlit)**: Streamlit uses port `8501` inside the monitoring container. Publish to the host (e.g., `-p 8501:8501`) to open the UI at `http://localhost:8501`.
- **Notes about cross-container connectivity**: the Airflow DAGs and the monitoring DAGs use `host.docker.internal` to reach services on the host (Windows Docker Desktop supports this). If you change host port mappings, update the DAGs or use a `docker-compose` network to simplify addressing.

**Quick file references**
- **ML API app**: `app.py` (Flask + `flask-restx` endpoints: `/model/train` and `/model/predict`).
- **ML model logic**: `MLModel.py` (preprocessing, training, loading staging model from MLflow, prediction helpers).
- **ML Dockerfile**: `Dockerfile` (project root) — builds the container that runs MLflow and the Flask app together.
- **Airflow files**: `Airflow_docker/Dockerfile` and `Airflow_docker/dags/*.py` (DAGs: `daily_model_training` and `daily_model_training_with_notification`).
- **Monitoring files**: `Monitoring_docker/Dockerfile`, `Monitoring_docker/app.py`, and the prepared CSVs `Monitoring_docker/FIFA23_official_data_80.csv`, `Monitoring_docker/FIFA23_official_data_20.csv`.

**How to run**

This project contains three runnable Docker components. Start each independently (or use a `docker-compose` file you add later).

1) ML service (MLflow + Flask API), from project root

```cmd
docker build -t fifa-ml-app .
docker run --name fifa-ml -p 8080:8080 -p 5102:5102 -d fifa-ml-app
```

Verify:
- API (Swagger / docs): `http://localhost:8080`
- MLflow UI: `http://localhost:5102`

Stop / remove:

```cmd
docker stop fifa-ml
docker rm fifa-ml
```

2) Airflow (orchestration), from repo root

```cmd
cd Airflow_docker
docker build -t fifa-airflow .
docker run --name fifa-airflow -p 8081:8080 -d fifa-airflow
```

Verify Airflow UI at `http://localhost:8081` (authentication is turned off).

Stop / remove:

```cmd
docker stop fifa-airflow
docker rm fifa-airflow
```

3) Monitoring (Streamlit + Evidently)

```cmd
cd Monitoring_docker
docker build -t fifa-monitoring .
docker run --name fifa-monitoring -p 8501:8501 -d fifa-monitoring
```

Open `http://localhost:8501` to use the monitoring UI. Use the CSV files located in `Monitoring_docker` for uploads (see note below).

- **Airflow web UI** (host): `http://localhost:8081`

- Stopping + removing Airflow container:

```cmd
docker stop fifa-airflow
docker rm fifa-airflow
```

**Airflow DAGs**
- `daily_model_training` — Calls `http://host.docker.internal:8080/model/train` with the CSV file `FIFA23_official_data_80.csv` (located in the DAGs folder inside the container). After training it compares the `test_R^2` metric of the new model with the currently staged model and transitions versions in MLflow if the new model is better or equal.
- `daily_model_training_with_notification` — Same as above but sends an email notification via `EmailOperator` when configured. The DAGs assume ML services are reachable at `host.docker.internal` and the ML container's host port mapping matches that expectation.

- SMTP / Email configuration (notification DAG):
  - To use `daily_model_training_with_notification` you must configure Airflow's SMTP settings so `EmailOperator` can send mail. Add these settings to `airflow.cfg` (or configure equivalent connection/SMTP settings via the Airflow UI):

```ini
smtp_host = smtp.example.com
smtp_starttls = True
smtp_ssl = False
smtp_user = your_username
smtp_password = your_password
smtp_port = 587
smtp_mail_from = your_email@example.com
```

**API endpoints & usage examples**
- **Train**
  - Endpoint: `POST /model/train`
  - Body: `multipart/form-data` with key `file` (CSV). The Flask API saves the upload as a temporary file and runs the training logic which logs artifacts and registers a model in MLflow.

- **Predict**
  - Endpoint: `POST /model/predict`
  - Body: JSON with key `inference_row` containing a list of 1 row shaped like the original CSV rows (see `data/example_inference_row.txt`).
  - For convenience you can copy the full JSON in `data/example_inference_row.txt` and post that exactly.

**MLflow model lifecycle notes**
- The app registers models under the name `FIFA Rating model`.
- The Flask app attempts to load the latest model in stage `Staging` at startup via the `MLModel` class.
- During training the code logs `train_r2` and `test_r2` metrics and then registers the model in MLflow. The DAGs query and compare `test_R^2` to decide on model transitions.

**Important implementation details discovered in the code**
- `app.py` sets `mlflow.set_tracking_uri("http://127.0.0.1:5102")` — inside the ML Docker container this connects to the MLflow server launched in the same container. Because Airflow is in a separate container, DAGs use `host.docker.internal:5102` to connect to MLflow on the host.
- The ML Docker `CMD` launches MLflow server and the Flask app in the same container using `mlflow server --host 0.0.0.0 --port 5102 ... & python app.py` so both services run concurrently inside that single container.
- `Dockerfile` for ML containers exposes only port `5102` explicitly, but the Flask app listens on `8080`. When running the container you must publish both ports (`-p 8080:8080 -p 5102:5102`).

**Troubleshooting**
- **Ports already in use**: map container ports to different host ports if `8080` or `5102` are used by other services (e.g., `-p 8082:8080 -p 5103:5102`). Update the Airflow DAGs if you change host ports (DAGs use `host.docker.internal:8080` and `host.docker.internal:5102`).

**Development notes**
- Python environment used during development: Python 3.12 (see `requirements.txt`).
- To run the Flask app locally (without Docker), ensure `mlflow` is running and `mlflow.set_tracking_uri` matches the MLflow server address.
- The preprocessing, encoders, and scalers are saved to MLflow via `mlflow.log_artifact` and `mlflow.log_dict` during training; the code in `MLModel.py` also contains helper functions to download these artifacts when loading a staging model.

**Monitoring (details & important note about uploads)**
- **Component**: Streamlit + Evidently monitoring app in `Monitoring_docker`. Entry point: `Monitoring_docker/app.py`.
- **Files to use**: use the two prepared CSVs in `Monitoring_docker` (`FIFA23_official_data_80.csv` and `FIFA23_official_data_20.csv`) when running the app and when trying the Streamlit uploader. Those CSVs were adapted to contain numerical columns expected by the monitoring logic.
- **Why this matters**: the monitoring app expects numeric columns for metric computations. Uploading the original unmodified FIFA CSV may contain categorical formats (e.g., currency strings, HTML in `Position`) that will cause parsing or metric failures. If you want to use other datasets, preprocess them the same way as the files in `Monitoring_docker`.