import os
import sys
import joblib
import pandas as pd
from flask import Flask, request, jsonify

# Add project root directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.train_recommender import HotelRecommender
sys.modules['__main__'].HotelRecommender = HotelRecommender

app = Flask(__name__)

# Paths to models
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
regression_model_path = os.path.join(MODELS_DIR, "flight_price_model.pkl")
classification_model_path = os.path.join(MODELS_DIR, "gender_classifier_model.pkl")
classification_encoder_path = os.path.join(MODELS_DIR, "gender_label_encoder.pkl")
recommender_model_path = os.path.join(MODELS_DIR, "hotel_recommender.pkl")

# Global variables for models
flight_model = None
gender_model = None
gender_encoder = None
recommender_model = None

def load_models():
    global flight_model, gender_model, gender_encoder, recommender_model
    try:
        if os.path.exists(regression_model_path):
            flight_model = joblib.load(regression_model_path)
            print("Loaded flight price model.")
        if os.path.exists(classification_model_path):
            gender_model = joblib.load(classification_model_path)
            print("Loaded gender classifier model.")
        if os.path.exists(classification_encoder_path):
            gender_encoder = joblib.load(classification_encoder_path)
            print("Loaded gender encoder.")
        if os.path.exists(recommender_model_path):
            recommender_model = joblib.load(recommender_model_path)
            print("Loaded hotel recommender model.")
    except Exception as e:
        print(f"Error loading models: {e}")

# Load models on startup
load_models()

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200

@app.route("/predict", methods=["POST"])
def predict():
    if flight_model is None:
        return jsonify({"error": "Flight price prediction model is not loaded"}), 503
    
    try:
        data = request.get_json()
        
        # Parse date to extract month and day_of_week
        date_str = data.get("date")
        if date_str:
            date_dt = pd.to_datetime(date_str)
            month = date_dt.month
            day_of_week = date_dt.dayofweek
        else:
            month = data.get("month", 1)
            day_of_week = data.get("day_of_week", 0)

        # Create input DataFrame
        input_data = {
            "distance": [float(data.get("distance", 0))],
            "time": [float(data.get("time", 0))],
            "month": [int(month)],
            "day_of_week": [int(day_of_week)],
            "age": [int(data.get("age", 0))],
            "from": [data.get("from", "")],
            "to": [data.get("to", "")],
            "flightType": [data.get("flightType", "")],
            "agency": [data.get("agency", "")],
            "company": [data.get("company", "")],
            "gender": [data.get("gender", "")]
        }
        
        df = pd.DataFrame(input_data)
        prediction = flight_model.predict(df)[0]
        
        return jsonify({
            "predicted_price": float(prediction)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/predict_gender", methods=["POST"])
def predict_gender():
    if gender_model is None or gender_encoder is None:
        return jsonify({"error": "Gender classification model is not loaded"}), 503
        
    try:
        data = request.get_json()
        
        input_data = {
            "age": [int(data.get("age", 0))],
            "num_flights": [int(data.get("num_flights", 0))],
            "total_flight_spend": [float(data.get("total_flight_spend", 0))],
            "avg_flight_price": [float(data.get("avg_flight_price", 0))],
            "avg_flight_distance": [float(data.get("avg_flight_distance", 0))],
            "avg_flight_time": [float(data.get("avg_flight_time", 0))],
            "num_hotel_stays": [int(data.get("num_hotel_stays", 0))],
            "total_hotel_spend": [float(data.get("total_hotel_spend", 0))],
            "avg_hotel_stay_days": [float(data.get("avg_hotel_stay_days", 0))],
            "avg_hotel_daily_price": [float(data.get("avg_hotel_daily_price", 0))],
            "company": [data.get("company", "")]
        }
        
        df = pd.DataFrame(input_data)
        pred_encoded = gender_model.predict(df)[0]
        prediction_label = gender_encoder.inverse_transform([pred_encoded])[0]
        
        # Predict probability if possible
        prob = None
        if hasattr(gender_model, "predict_proba"):
            probs = gender_model.predict_proba(df)[0]
            prob = float(probs[pred_encoded])

        return jsonify({
            "gender": prediction_label,
            "probability": prob
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/recommend", methods=["GET", "POST"])
def recommend():
    if recommender_model is None:
        return jsonify({"error": "Hotel recommender model is not loaded"}), 503
        
    try:
        # Get userCode from query parameter or json body
        user_code = None
        top_n = 5
        
        if request.method == "POST":
            data = request.get_json() or {}
            user_code = data.get("userCode")
            top_n = int(data.get("top_n", 5))
        else:
            user_code = request.args.get("userCode")
            top_n = int(request.args.get("top_n", 5))

        if user_code is None:
            return jsonify({"error": "userCode parameter is required"}), 400

        # Cast to integer if possible since raw userCodes are numeric
        try:
            user_code = int(user_code)
        except ValueError:
            pass # Keep as string if it isn't an int
            
        recommendations = recommender_model.recommend(user_code, top_n=top_n)
        
        return jsonify({
            "userCode": user_code,
            "recommendations": recommendations
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    # Force reload of models right before running
    load_models()
    app.run(host="0.0.0.0", port=5000, debug=True)
