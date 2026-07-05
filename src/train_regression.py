import os
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
import mlflow
import mlflow.sklearn
import joblib

def train_regression():
    # Define paths
    processed_dir = os.path.join("data", "processed")
    train_path = os.path.join(processed_dir, "flights_train.csv")
    test_path = os.path.join(processed_dir, "flights_test.csv")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError("Processed flights datasets not found. Run data_prep.py first.")

    print("Loading preprocessed flight datasets...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Define target and features
    target_col = "price"
    
    # Features to use
    numeric_features = ["distance", "time", "month", "day_of_week", "age"]
    categorical_features = ["from", "to", "flightType", "agency", "company", "gender"]
    
    X_train = train_df[numeric_features + categorical_features]
    y_train = train_df[target_col]
    X_test = test_df[numeric_features + categorical_features]
    y_test = test_df[target_col]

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
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": 42
    }

    # Model pipeline
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", XGBRegressor(**params))
        ]
    )

    # Setup MLflow
    mlflow.set_experiment("Flight Price Prediction")

    print("Starting MLflow run and training model...")
    with mlflow.start_run():
        # Log hyperparameters
        for k, v in params.items():
            mlflow.log_param(k, v)

        # Train model
        model_pipeline.fit(X_train, y_train)

        # Predictions
        y_pred = model_pipeline.predict(X_test)

        # Compute metrics
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        print(f"Metrics - RMSE: {rmse:.2f}, MAE: {mae:.2f}, R2: {r2:.2f}")

        # Log metrics
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        # Log model
        mlflow.sklearn.log_model(
            sk_model=model_pipeline,
            artifact_path="flight-price-model",
            registered_model_name="FlightPriceRegressor",
            skops_trusted_types=["xgboost.core.Booster", "xgboost.sklearn.XGBRegressor"]
        )
        print("Model and metrics successfully logged to MLflow.")

        # Save model locally for offline serving
        model_dir = "models"
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(model_pipeline, os.path.join(model_dir, "flight_price_model.pkl"))
        print("Model saved locally to models/flight_price_model.pkl")

if __name__ == "__main__":
    train_regression()
