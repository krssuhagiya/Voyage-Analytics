# Voyage Analytics: Integrating MLOps in Travel

Productionization of ML Systems for travel price prediction, user classification, and hotel recommendation — built using real MLOps practices (tracking, APIs, containers, orchestration, and scalable deployment).

## Project Overview

This project uses three datasets — `users.csv`, `flights.csv`, and `hotels.csv` — to build and deploy three machine learning systems:

1. **Flight Price Prediction** (Regression)
2. **User Gender Classification** (Classification)
3. **Hotel Recommendation** (Recommendation System)

Each model is trained, tracked, served via API, containerized, and deployed using modern MLOps tooling.

## Tech Stack

| Component         | Tool                  |
|--------------------|-----------------------|
| Modeling           | scikit-learn / XGBoost|
| Experiment Tracking| MLflow                |
| API Serving        | Flask                 |
| Containerization   | Docker                |
| Orchestration      | Apache Airflow        |
| Scalable Deployment| Kubernetes            |
| Visualization UI   | Streamlit             |

## Project Structure

```
voyage-analytics/
├── data/                  # Raw and processed datasets
├── notebooks/             # EDA and experimentation
├── src/                   # Training scripts
│   ├── data_prep.py
│   ├── train_regression.py
│   ├── train_classification.py
│   └── train_recommender.py
├── api/                   # Flask REST API
│   ├── app.py
│   └── requirements.txt
├── streamlit_app/         # Hotel recommendation UI
│   └── app.py
├── airflow/                # Automated training pipeline
│   └── dags/
├── docker/                 # Dockerfiles
├── k8s/                    # Kubernetes manifests
├── mlflow/                  # Experiment tracking artifacts
└── README.md
```

## Pipeline

The project follows a single repeating pipeline applied across all three models:

**Data → Model → Tracking (MLflow) → API (Flask) → Container (Docker) → Deployment (Kubernetes) → Automation (Airflow)**

## Setup

### 1. Clone and install dependencies
```bash
git clone <repo-url>
cd voyage-analytics
pip install -r requirements.txt
```

### 2. Run EDA and train the regression model
```bash
python src/data_prep.py
python src/train_regression.py
```

### 3. Track experiments with MLflow
```bash
mlflow ui
```
Visit `http://localhost:5000` to compare runs and pick the best model.

### 4. Run the Flask API locally
```bash
cd api
python app.py
```
Test:
```bash
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d '{"distance": 500, "agency": "FHN", "flightType": "economic"}'
```

### 5. Build and run with Docker
```bash
docker build -t flight-price-api -f docker/Dockerfile.api .
docker run -p 5000:5000 flight-price-api
```

### 6. Deploy to Kubernetes
```bash
kubectl apply -f k8s/deployment.yaml
kubectl get pods
```

### 7. Run the Airflow pipeline
```bash
cd airflow
docker-compose up
```
Visit `http://localhost:8080` to trigger and monitor the DAG.

### 8. Launch the Streamlit recommendation app
```bash
cd streamlit_app
streamlit run app.py
```

## Models

### 1. Flight Price Prediction (Regression)
Predicts flight price using features such as distance, time, agency, flight type, and route. Served via `/predict` endpoint.

### 2. Gender Classification
Classifies user gender based on travel behavior and profile data. Served via `/predict_gender` endpoint.

### 3. Hotel Recommendation
Recommends hotels based on user preferences and historical booking data using content-based / collaborative filtering. Surfaced through the Streamlit app.

## Status

| Component                  | Status |
|------------------------------|--------|
| EDA                          | ⬜      |
| Regression model             | ⬜      |
| MLflow tracking              | ⬜      |
| Flask API                    | ⬜      |
| Dockerized API               | ⬜      |
| Kubernetes deployment        | ⬜      |
| Gender classification model  | ⬜      |
| Hotel recommendation model   | ⬜      |
| Streamlit app                | ⬜      |
| Airflow automation           | ⬜      |

## Notes

- All models are tracked in MLflow for version comparison.
- API and Streamlit app are containerized independently for separate scaling.
- Airflow automates retraining; it is added last once the manual pipeline is fully validated.
