from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
import sys
import os

# Ensure the root folder is on the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

# Import pipeline steps
from src.data_prep import prepare_data
from src.train_regression import train_regression
from src.train_classification import train_classification
from src.train_recommender import train_recommender

default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "start_date": datetime(2026, 6, 28),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    "voyage_analytics_retraining",
    default_args=default_args,
    description="Automated retraining pipeline for Voyage Analytics travel models",
    schedule_interval=timedelta(days=1),
    catchup=False,
) as dag:

    # Task 1: Data Preprocessing
    preprocess_task = PythonOperator(
        task_id="data_preparation",
        python_callable=prepare_data,
    )

    # Task 2: Flight Price Regression Retraining
    train_regression_task = PythonOperator(
        task_id="train_flight_regression",
        python_callable=train_regression,
    )

    # Task 3: Gender Classification Retraining
    train_classification_task = PythonOperator(
        task_id="train_gender_classification",
        python_callable=train_classification,
    )

    # Task 4: Hotel Recommender Retraining
    train_recommender_task = PythonOperator(
        task_id="train_hotel_recommender",
        python_callable=train_recommender,
    )

    # Define DAG execution flow
    preprocess_task >> [train_regression_task, train_classification_task, train_recommender_task]
