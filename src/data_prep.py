import os
import pandas as pd
from sklearn.model_selection import train_test_split

def prepare_data():
    # Define paths
    raw_dir = "data"
    processed_dir = os.path.join("data", "processed")
    os.makedirs(processed_dir, exist_ok=True)

    print("Loading raw datasets...")
    users = pd.read_csv(os.path.join(raw_dir, "users.csv"))
    flights = pd.read_csv(os.path.join(raw_dir, "flights.csv"))
    hotels = pd.read_csv(os.path.join(raw_dir, "hotels.csv"))

    # Rename code in users to userCode and name to userName for easier merging
    users = users.rename(columns={"code": "userCode", "name": "userName"})

    print("--- Preparing Flight Price Regression Data ---")
    # Merge flights with user details
    flights_merged = pd.merge(flights, users, on="userCode", how="left")
    
    # Feature Engineering on dates
    flights_merged["date"] = pd.to_datetime(flights_merged["date"])
    flights_merged["month"] = flights_merged["date"].dt.month
    flights_merged["day_of_week"] = flights_merged["date"].dt.dayofweek
    
    # Drop date column as it's not directly usable by most models
    flights_merged = flights_merged.drop(columns=["date"])
    
    # Train-test split for regression
    flights_train, flights_test = train_test_split(flights_merged, test_size=0.2, random_state=42)
    
    flights_train.to_csv(os.path.join(processed_dir, "flights_train.csv"), index=False)
    flights_test.to_csv(os.path.join(processed_dir, "flights_test.csv"), index=False)
    print(f"Regression data split and saved. Train size: {len(flights_train)}, Test size: {len(flights_test)}")

    print("\n--- Preparing User Gender Classification Data ---")
    # Aggregate flight statistics per user
    flight_aggs = flights.groupby("userCode").agg(
        num_flights=("travelCode", "count"),
        total_flight_spend=("price", "sum"),
        avg_flight_price=("price", "mean"),
        avg_flight_distance=("distance", "mean"),
        avg_flight_time=("time", "mean")
    ).reset_index()

    # Aggregate hotel statistics per user
    hotel_aggs = hotels.groupby("userCode").agg(
        num_hotel_stays=("travelCode", "count"),
        total_hotel_spend=("total", "sum"),
        avg_hotel_stay_days=("days", "mean"),
        avg_hotel_daily_price=("price", "mean")
    ).reset_index()

    # Merge aggregated travel features with user demographic profiles
    user_behavior = pd.merge(users, flight_aggs, on="userCode", how="left")
    user_behavior = pd.merge(user_behavior, hotel_aggs, on="userCode", how="left")

    # Fill NaN values for users who might not have flights or hotels
    fill_cols = [
        "num_flights", "total_flight_spend", "avg_flight_price", 
        "avg_flight_distance", "avg_flight_time", "num_hotel_stays", 
        "total_hotel_spend", "avg_hotel_stay_days", "avg_hotel_daily_price"
    ]
    user_behavior[fill_cols] = user_behavior[fill_cols].fillna(0)

    # Train-test split for classification (stratified by gender)
    # Filter out users with missing gender labels if any
    user_behavior = user_behavior.dropna(subset=["gender"])
    
    gender_train, gender_test = train_test_split(
        user_behavior, test_size=0.2, random_state=42, stratify=user_behavior["gender"]
    )
    
    gender_train.to_csv(os.path.join(processed_dir, "gender_train.csv"), index=False)
    gender_test.to_csv(os.path.join(processed_dir, "gender_test.csv"), index=False)
    print(f"Classification data split and saved. Train size: {len(gender_train)}, Test size: {len(gender_test)}")

    print("\n--- Preparing Hotel Recommendation Data ---")
    # For recommendation, we want users, hotels and places
    # We can save a combined hotel-user booking history
    hotel_bookings = pd.merge(hotels, users, on="userCode", how="left")
    hotel_bookings.to_csv(os.path.join(processed_dir, "hotel_bookings_processed.csv"), index=False)
    print(f"Hotel bookings data processed and saved. Rows: {len(hotel_bookings)}")

if __name__ == "__main__":
    prepare_data()
