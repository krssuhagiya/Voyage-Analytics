import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.train_recommender import HotelRecommender
sys.modules['__main__'].HotelRecommender = HotelRecommender

# Set page config
st.set_page_config(
    page_title="Voyage Analytics Portal",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #1f4068, #162447, #e43f5a);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        font-size: 1.2rem;
        color: #6c757d;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1.5rem;
        border: 1px solid #e9ecef;
        box-shadow: 0 4px 6px rgba(0,0,0,0.02);
    }
</style>
""", unsafe_allow_html=True)

# Define paths
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

# Load helper data for dropdowns
@st.cache_data
def load_helper_data():
    try:
        users = pd.read_csv(os.path.join(DATA_DIR, "users.csv"))
        flights = pd.read_csv(os.path.join(DATA_DIR, "flights.csv"))
        hotels = pd.read_csv(os.path.join(DATA_DIR, "hotels.csv"))
        return users, flights, hotels
    except Exception as e:
        st.error(f"Error loading datasets: {e}")
        return None, None, None

users_df, flights_df, hotels_df = load_helper_data()

# Load models
@st.cache_resource
def load_models():
    models = {}
    try:
        reg_path = os.path.join(MODELS_DIR, "flight_price_model.pkl")
        clf_path = os.path.join(MODELS_DIR, "gender_classifier_model.pkl")
        enc_path = os.path.join(MODELS_DIR, "gender_label_encoder.pkl")
        rec_path = os.path.join(MODELS_DIR, "hotel_recommender.pkl")
        
        if os.path.exists(reg_path):
            models["flight"] = joblib.load(reg_path)
        if os.path.exists(clf_path):
            models["gender"] = joblib.load(clf_path)
        if os.path.exists(enc_path):
            models["gender_encoder"] = joblib.load(enc_path)
        if os.path.exists(rec_path):
            models["recommender"] = joblib.load(rec_path)
    except Exception as e:
        st.warning(f"Some models could not be loaded. Please ensure training scripts have run. Error: {e}")
    return models

models = load_models()

# Sidebar Navigation
st.sidebar.image("https://img.icons8.com/clouds/200/airplane-take-off.png", width=150)
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio(
    "Choose a service:",
    ["Dashboard Overview", "Flight Price Prediction", "User Gender Classification", "Hotel Recommendation"]
)

st.sidebar.markdown("---")
st.sidebar.info("Voyage Analytics is a production MLOps system integrated with MLflow model logging, Flask endpoint serving, and containerized deployment.")

# Main Portal Header
st.markdown("<div class='main-title'>Voyage Analytics</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Travel intelligence, price optimization, and recommendation engines</div>", unsafe_allow_html=True)

# ----------------- Dashboard Overview -----------------
if app_mode == "Dashboard Overview":
    st.header("System Overview")
    
    if users_df is not None:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class='metric-card'>
                <h3>Registered Users</h3>
                <h2 style='color:#1f4068;'>{len(users_df)}</h2>
                <p>Profile and demographic details tracked</p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class='metric-card'>
                <h3>Flight Records</h3>
                <h2 style='color:#1f4068;'>{len(flights_df)}</h2>
                <p>Historical flight listings and booking behavior</p>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class='metric-card'>
                <h3>Hotel Stays</h3>
                <h2 style='color:#1f4068;'>{len(hotels_df)}</h2>
                <p>Hotel bookings across multiple destinations</p>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br><br>", unsafe_allow_html=True)
        
        # Plot some data distributions
        st.subheader("Data Distributions")
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.histplot(flights_df["price"], bins=30, kde=True, color="#1f4068", ax=ax)
            ax.set_title("Flight Price Distribution")
            ax.set_xlabel("Price ($)")
            st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.countplot(data=users_df, x="gender", palette="Set2", ax=ax)
            ax.set_title("User Gender Split")
            st.pyplot(fig)
    else:
        st.warning("Please make sure raw datasets are placed in the 'data/' folder.")

# ----------------- Flight Price Prediction -----------------
elif app_mode == "Flight Price Prediction":
    st.header("Flight Price Predictor (Regression Model)")
    
    if "flight" not in models:
        st.error("Flight Price Prediction model is not loaded. Train the model using train_regression.py first.")
    else:
        st.write("Fill in the flight parameters to estimate the ticket cost.")
        
        # User Selection to auto-populate some fields if desired
        auto_populate = st.checkbox("Auto-populate with an existing user's data")
        selected_user = None
        user_row = None
        
        if auto_populate and users_df is not None:
            user_id = st.selectbox("Select User Code:", users_df["code"].tolist())
            user_row = users_df[users_df["code"] == user_id].iloc[0]
            st.info(f"Populated: {user_row['name']}, Age {user_row['age']}, Company {user_row['company']}, Gender {user_row['gender']}")

        # Form fields
        col1, col2 = st.columns(2)
        with col1:
            origin_list = sorted(flights_df["from"].unique().tolist()) if flights_df is not None else []
            dest_list = sorted(flights_df["to"].unique().tolist()) if flights_df is not None else []
            agency_list = sorted(flights_df["agency"].unique().tolist()) if flights_df is not None else []
            flight_types = sorted(flights_df["flightType"].unique().tolist()) if flights_df is not None else []

            from_loc = st.selectbox("From (Origin):", origin_list)
            to_loc = st.selectbox("To (Destination):", dest_list)
            agency = st.selectbox("Airline Agency:", agency_list)
            flight_type = st.selectbox("Flight Class:", flight_types)
            distance = st.slider("Flight Distance (km):", min_value=100.0, max_value=2500.0, value=600.0, step=10.0)
            time = st.slider("Flight Duration (hours):", min_value=0.5, max_value=8.0, value=2.0, step=0.1)

        with col2:
            gender_val = user_row["gender"] if user_row is not None else st.selectbox("User Gender:", ["male", "female"])
            age_val = int(user_row["age"]) if user_row is not None else st.number_input("User Age:", min_value=18, max_value=100, value=30)
            company_list = sorted(users_df["company"].unique().tolist()) if users_df is not None else []
            company_val = user_row["company"] if user_row is not None else st.selectbox("User Company:", company_list)
            date_val = st.date_input("Travel Date:")
            
        if st.button("Predict Flight Price"):
            # Prepare inputs
            month = date_val.month
            day_of_week = date_val.weekday()
            
            input_df = pd.DataFrame({
                "distance": [distance],
                "time": [time],
                "month": [month],
                "day_of_week": [day_of_week],
                "age": [age_val],
                "from": [from_loc],
                "to": [to_loc],
                "flightType": [flight_type],
                "agency": [agency],
                "company": [company_val],
                "gender": [gender_val]
            })
            
            # Predict
            pred_price = models["flight"].predict(input_df)[0]
            st.success(f"Estimated Ticket Price: **${pred_price:,.2f}**")

# ----------------- User Gender Classification -----------------
elif app_mode == "User Gender Classification":
    st.header("User Gender Classifier (Classification Model)")
    
    if "gender" not in models or "gender_encoder" not in models:
        st.error("Gender classification model is not loaded. Train the model using train_classification.py first.")
    else:
        st.write("Classify user gender profile based on their demography and travel behavior statistics.")
        
        # User Selection to auto-populate
        auto_populate = st.checkbox("Auto-populate with an existing user's behavior")
        user_row = None
        
        # We need processed or raw behaviors
        if auto_populate and users_df is not None:
            user_id = st.selectbox("Select User Code to inspect:", users_df["code"].tolist())
            # Find their profile
            user_profile = users_df[users_df["code"] == user_id].iloc[0]
            # Aggregate their stats
            user_flights = flights_df[flights_df["userCode"] == user_id] if flights_df is not None else pd.DataFrame()
            user_hotels = hotels_df[hotels_df["userCode"] == user_id] if hotels_df is not None else pd.DataFrame()
            
            st.info(f"Populated statistics for: {user_profile['name']}")
            
            age_input = int(user_profile["age"])
            company_input = user_profile["company"]
            num_flights = len(user_flights)
            total_flight_spend = user_flights["price"].sum() if num_flights > 0 else 0.0
            avg_flight_price = user_flights["price"].mean() if num_flights > 0 else 0.0
            avg_flight_distance = user_flights["distance"].mean() if num_flights > 0 else 0.0
            avg_flight_time = user_flights["time"].mean() if num_flights > 0 else 0.0
            
            num_hotel_stays = len(user_hotels)
            total_hotel_spend = user_hotels["total"].sum() if num_hotel_stays > 0 else 0.0
            avg_hotel_stay_days = user_hotels["days"].mean() if num_hotel_stays > 0 else 0.0
            avg_hotel_daily_price = user_hotels["price"].mean() if num_hotel_stays > 0 else 0.0
        else:
            # Manual inputs
            col1, col2 = st.columns(2)
            with col1:
                age_input = st.number_input("User Age:", min_value=18, max_value=100, value=30)
                company_list = sorted(users_df["company"].unique().tolist()) if users_df is not None else []
                company_input = st.selectbox("Company:", company_list)
                num_flights = st.number_input("Number of Flights:", min_value=0, value=5)
                total_flight_spend = st.number_input("Total Flight Spend ($):", min_value=0.0, value=2500.0)
                avg_flight_price = st.number_input("Avg Flight Price ($):", min_value=0.0, value=500.0)
            with col2:
                avg_flight_distance = st.number_input("Avg Flight Distance (km):", min_value=0.0, value=800.0)
                avg_flight_time = st.number_input("Avg Flight Duration (hrs):", min_value=0.0, value=2.0)
                num_hotel_stays = st.number_input("Number of Hotel Stays:", min_value=0, value=2)
                total_hotel_spend = st.number_input("Total Hotel Spend ($):", min_value=0.0, value=800.0)
                avg_hotel_stay_days = st.number_input("Avg Hotel Stay Duration (days):", min_value=0.0, value=3.0)
                avg_hotel_daily_price = st.number_input("Avg Hotel Daily Price ($):", min_value=0.0, value=150.0)

        if st.button("Classify Gender"):
            input_df = pd.DataFrame({
                "age": [age_input],
                "num_flights": [num_flights],
                "total_flight_spend": [total_flight_spend],
                "avg_flight_price": [avg_flight_price],
                "avg_flight_distance": [avg_flight_distance],
                "avg_flight_time": [avg_flight_time],
                "num_hotel_stays": [num_hotel_stays],
                "total_hotel_spend": [total_hotel_spend],
                "avg_hotel_stay_days": [avg_hotel_stay_days],
                "avg_hotel_daily_price": [avg_hotel_daily_price],
                "company": [company_input]
            })
            
            # Predict
            pred_encoded = models["gender"].predict(input_df)[0]
            gender_label = models["gender_encoder"].inverse_transform([pred_encoded])[0]
            
            prob = None
            if hasattr(models["gender"], "predict_proba"):
                probs = models["gender"].predict_proba(input_df)[0]
                prob = probs[pred_encoded]
                
            st.success(f"Classified Gender Profile: **{gender_label.upper()}**")
            if prob is not None:
                st.info(f"Confidence score: **{prob * 100:.2f}%**")

# ----------------- Hotel Recommendation -----------------
elif app_mode == "Hotel Recommendation":
    st.header("Hotel Recommender System")
    
    if "recommender" not in models:
        st.error("Hotel recommender model is not loaded. Train the model using train_recommender.py first.")
    elif users_df is not None:
        st.write("Generate personalized hotel recommendations based on traveler booking history.")
        
        user_id = st.selectbox("Select User Profile for Recommendation:", users_df["code"].tolist())
        user_row = users_df[users_df["code"] == user_id].iloc[0]
        
        st.markdown(f"### Travel Profile for **{user_row['name']}**")
        st.write(f"**Age:** {user_row['age']} | **Company:** {user_row['company']} | **Gender:** {user_row['gender']}")
        
        # Display user booking history
        user_bookings = hotels_df[hotels_df["userCode"] == user_id] if hotels_df is not None else pd.DataFrame()
        
        if len(user_bookings) > 0:
            st.markdown("**Historical Bookings:**")
            st.dataframe(user_bookings[["name", "place", "days", "price", "total", "date"]])
        else:
            st.info("This user has no prior hotel stays (Cold Start user).")

        if st.button("Generate Recommendations"):
            recs = models["recommender"].recommend(user_id, top_n=5)
            
            st.markdown("### Top Hotel Recommendations:")
            recs_df = pd.DataFrame(recs)
            # Rename columns for presentation
            recs_df = recs_df.rename(columns={
                "name": "Hotel Name",
                "place": "Location (City)",
                "score": "Interest Index (Total Days Stayed by Similars)",
                "bookings": "Popularity Bookings count"
            })
            st.table(recs_df)
