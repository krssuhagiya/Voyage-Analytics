# Voyage Analytics: Setup & Execution Guide

This guide provides instructions to set up the environment, preprocess datasets, train machine learning models, run the Flask API serving layer, and launch the Streamlit frontend.

---

## 📋 Prerequisites

Make sure you have the following installed on your system:
- **Python** (version 3.10 or 3.11 recommended)
- **Git** (optional, to clone repository)
- **Docker Desktop** (optional, for containerization)

---

## 🛠️ Step 1: Environment Setup

1. **Open your terminal** (PowerShell or Command Prompt) and navigate to the project directory:
   ```cmd
   cd "D:\New folder"
   ```

2. **Create a virtual environment** (if not already created):
   ```cmd
   python -m venv .venv
   ```

3. **Activate the virtual environment**:
   - On **PowerShell**:
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
   - On **Command Prompt (CMD)**:
     ```cmd
     .venv\Scripts\activate.bat
     ```

4. **Install all required dependencies**:
   ```cmd
   pip install -r requirements.txt
   ```

---

## ⚙️ Step 2: Running the Machine Learning Pipeline

Before serving predictions, you must clean the data and train the models. Run the following scripts sequentially:

1. **Preprocess datasets** (extracts temporal features, splits into train/test sets):
   ```cmd
   python src/data_prep.py
   ```

2. **Train the Flight Price Predictor** (Regression model):
   ```cmd
   python src/train_regression.py
   ```

3. **Train the User Gender Classifier** (Classification model):
   ```cmd
   python src/train_classification.py
   ```

4. **Train the Hotel Recommender** (Collaborative recommendation model):
   ```cmd
   python src/train_recommender.py
   ```

All training scripts will automatically track hyperparameters, metrics, and models to your local MLflow instance while dumping offline models into the [models/](file:///d:/New%20folder/models) directory.

---

## 🖥️ Step 3: Running the Application Services

Once model artifacts exist, you can serve and interact with them.

### Option A: Running locally on your machine

1. **Start the Flask REST API server**:
   ```cmd
   python api/app.py
   ```
   *The API will start and bind to `http://localhost:5000`.*

2. **Validate the API endpoints** (in a separate activated terminal):
   ```cmd
   python test_api.py
   ```
   This script runs automated tests verifying predictions for `/predict`, `/predict_gender`, and `/recommend` endpoints.

3. **Start the Streamlit visual portal**:
   ```cmd
   streamlit run streamlit_app/app.py
   ```
   *This automatically opens `http://localhost:8501` in your browser.*

---

### Option B: Running with Docker (Containerized)

If you prefer executing the services inside isolated containers:
1. Make sure **Docker Desktop** is running.
2. Build and start the containers using Docker Compose:
   ```cmd
   docker-compose up --build
   ```
3. Open `http://localhost:8501` to view the Streamlit interface.

---

## 📊 Monitoring with MLflow

To review training metrics, parameters, and comparison plots interactively:
1. Start the MLflow UI server:
   ```cmd
   mlflow ui
   ```
2. Navigate to `http://localhost:5000` in your web browser.
