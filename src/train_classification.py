import os
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
import mlflow
import mlflow.sklearn
import joblib

def train_classification():
    # Define paths
    processed_dir = os.path.join("data", "processed")
    train_path = os.path.join(processed_dir, "gender_train.csv")
    test_path = os.path.join(processed_dir, "gender_test.csv")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError("Processed gender datasets not found. Run data_prep.py first.")

    print("Loading preprocessed user behavior datasets...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Encode label: gender
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_df["gender"])
    y_test = label_encoder.transform(test_df["gender"])

    # Features to use
    numeric_features = [
        "age", "num_flights", "total_flight_spend", "avg_flight_price", 
        "avg_flight_distance", "avg_flight_time", "num_hotel_stays", 
        "total_hotel_spend", "avg_hotel_stay_days", "avg_hotel_daily_price"
    ]
    categorical_features = ["company"]

    X_train = train_df[numeric_features + categorical_features]
    X_test = test_df[numeric_features + categorical_features]

    # Preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
        ]
    )

    # Hyperparameters
    params = {
        "n_estimators": 100,
        "max_depth": 5,
        "learning_rate": 0.1,
        "use_label_encoder": False,
        "eval_metric": "logloss",
        "random_state": 42
    }

    # Model pipeline
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", XGBClassifier(**params))
        ]
    )

    # Setup MLflow
    mlflow.set_experiment("User Gender Classification")

    print("Starting MLflow run and training classification model...")
    with mlflow.start_run():
        # Log hyperparameters
        for k, v in params.items():
            mlflow.log_param(k, v)

        # Train model
        model_pipeline.fit(X_train, y_train)

        # Predictions
        y_pred = model_pipeline.predict(X_test)

        # Compute metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="macro")
        recall = recall_score(y_test, y_pred, average="macro")
        f1 = f1_score(y_test, y_pred, average="macro")

        print(f"Metrics - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")

        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        # Log model
        mlflow.sklearn.log_model(
            sk_model=model_pipeline,
            artifact_path="gender-classifier-model",
            registered_model_name="GenderClassifier",
            skops_trusted_types=["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"]
        )
        
        # Log class labels encoder classes as artifacts or parameters
        mlflow.log_param("classes", list(label_encoder.classes_))
        print("Model and metrics successfully logged to MLflow.")

        # Save model and encoder locally for offline serving
        model_dir = "models"
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(model_pipeline, os.path.join(model_dir, "gender_classifier_model.pkl"))
        joblib.dump(label_encoder, os.path.join(model_dir, "gender_label_encoder.pkl"))
        print("Model and label encoder saved locally to models/")

if __name__ == "__main__":
    train_classification()
