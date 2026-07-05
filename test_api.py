import urllib.request
import urllib.parse
import json

def test_endpoint(url, data=None, method="POST"):
    headers = {"Content-Type": "application/json"}
    req_data = None
    if data is not None:
        req_data = json.dumps(data).encode("utf-8")
        
    req = urllib.request.Request(url, data=req_data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as response:
            res_data = response.read().decode("utf-8")
            print(f"\n==========================================")
            print(f"SUCCESS: {url} ({method})")
            print(f"==========================================")
            print(json.dumps(json.loads(res_data), indent=2))
    except urllib.error.HTTPError as e:
        print(f"\n==========================================")
        print(f"ERROR: {url} ({method})")
        print(f"==========================================")
        print(f"Status code: {e.code}")
        print(e.read().decode("utf-8"))
    except Exception as e:
        print(f"\n==========================================")
        print(f"FAILED: {url} ({method})")
        print(f"==========================================")
        print(str(e))

if __name__ == "__main__":
    print("Initializing Flask API validation...")
    
    # 1. Test Flight Price Prediction
    flight_payload = {
        "distance": 500.0,
        "time": 1.7,
        "agency": "CloudFy",
        "flightType": "economic",
        "from": "Recife (PE)",
        "to": "Florianopolis (SC)",
        "company": "4You",
        "gender": "male",
        "age": 21,
        "date": "2019-09-26"
    }
    test_endpoint("http://127.0.0.1:5000/predict", flight_payload, "POST")
    
    # 2. Test User Gender Classification
    gender_payload = {
        "age": 30,
        "company": "4You",
        "num_flights": 5,
        "total_flight_spend": 2500.0,
        "avg_flight_price": 500.0,
        "avg_flight_distance": 800.0,
        "avg_flight_time": 2.0,
        "num_hotel_stays": 2,
        "total_hotel_spend": 800.0,
        "avg_hotel_stay_days": 3.0,
        "avg_hotel_daily_price": 150.0
    }
    test_endpoint("http://127.0.0.1:5000/predict_gender", gender_payload, "POST")
    
    # 3. Test Hotel Recommendation
    test_endpoint("http://127.0.0.1:5000/recommend?userCode=10", method="GET")
