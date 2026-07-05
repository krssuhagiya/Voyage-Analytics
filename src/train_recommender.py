import os
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import mlflow
import mlflow.pyfunc

class HotelRecommender:
    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors
        self.user_hotel_matrix = None
        self.user_similarity = None
        self.hotel_booking_history = None

    def fit(self, hotel_bookings):
        self.hotel_booking_history = hotel_bookings
        
        # Create user-hotel interaction matrix based on stay days (or counts)
        self.user_hotel_matrix = hotel_bookings.pivot_table(
            index="userCode", 
            columns="name", 
            values="days", 
            aggfunc="sum", 
            fill_value=0
        )
        
        # Compute cosine similarity between users
        similarity = cosine_similarity(self.user_hotel_matrix)
        self.user_similarity = pd.DataFrame(
            similarity, 
            index=self.user_hotel_matrix.index, 
            columns=self.user_hotel_matrix.index
        )
        return self

    def recommend(self, user_code, top_n=5):
        # Handle new user / cold-start
        if self.user_hotel_matrix is None or user_code not in self.user_hotel_matrix.index:
            popular = self.hotel_booking_history.groupby(["name", "place"]).agg(
                score=("days", "sum"),
                bookings=("travelCode", "count")
            ).reset_index().sort_values(by="bookings", ascending=False)
            return popular.head(top_n).to_dict(orient="records")

        # Get similarities for this user
        similar_users = self.user_similarity[user_code].sort_values(ascending=False)
        similar_users = similar_users.drop(user_code) # Exclude target user
        top_users = similar_users.head(self.n_neighbors).index

        # Find hotels stayed at by similar users
        similar_bookings = self.hotel_booking_history[self.hotel_booking_history["userCode"].isin(top_users)]
        
        # Find hotels already stayed at by this user
        user_bookings = self.hotel_booking_history[self.hotel_booking_history["userCode"] == user_code]
        user_hotels = set(user_bookings["name"].unique())

        # Filter out hotels already booked by the user
        recommendations = similar_bookings[~similar_bookings["name"].isin(user_hotels)]

        # Rank candidate hotels
        ranked = recommendations.groupby(["name", "place"]).agg(
            score=("days", "sum"),
            bookings=("travelCode", "count")
        ).reset_index().sort_values(by=["score", "bookings"], ascending=False)

        # If we have less recommendations than requested top_n, backfill with popular ones
        if len(ranked) < top_n:
            popular_all = self.hotel_booking_history.groupby(["name", "place"]).agg(
                score=("days", "sum"),
                bookings=("travelCode", "count")
            ).reset_index().sort_values(by="bookings", ascending=False)
            
            # Filter out what's already recommended or booked by user
            popular_filtered = popular_all[
                (~popular_all["name"].isin(user_hotels)) & 
                (~popular_all["name"].isin(ranked["name"]))
            ]
            ranked = pd.concat([ranked, popular_filtered]).head(top_n)

        return ranked.head(top_n).to_dict(orient="records")

# Wrapper class for MLflow python_function loading
class MLflowHotelRecommenderWrapper(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.recommender = joblib.load(context.artifacts["model_path"])

    def predict(self, context, model_input):
        """
        model_input is expected to be a pandas DataFrame with a 'userCode' column
        or list of userCodes.
        """
        results = []
        user_codes = model_input["userCode"].tolist()
        for code in user_codes:
            recs = self.recommender.recommend(code)
            results.append(recs)
        return results

def train_recommender():
    processed_dir = os.path.join("data", "processed")
    bookings_path = os.path.join(processed_dir, "hotel_bookings_processed.csv")

    if not os.path.exists(bookings_path):
        raise FileNotFoundError("Processed hotel bookings dataset not found. Run data_prep.py first.")

    print("Loading processed hotel booking records...")
    bookings_df = pd.read_csv(bookings_path)

    print("Fitting collaborative filtering recommender model...")
    recommender = HotelRecommender(n_neighbors=5)
    recommender.fit(bookings_df)

    # Save to a local pickle file
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "hotel_recommender.pkl")
    joblib.dump(recommender, model_path)
    print(f"Model saved locally to {model_path}")

    # Log to MLflow
    mlflow.set_experiment("Hotel Recommendation")
    
    print("Starting MLflow run and logging recommender model...")
    with mlflow.start_run():
        mlflow.log_param("n_neighbors", recommender.n_neighbors)
        
        # Log custom pyfunc model
        mlflow.pyfunc.log_model(
            artifact_path="hotel-recommender-model",
            python_model=MLflowHotelRecommenderWrapper(),
            artifacts={"model_path": model_path},
            registered_model_name="HotelRecommenderSystem"
        )
        print("Recommender model successfully logged to MLflow.")

if __name__ == "__main__":
    train_recommender()
