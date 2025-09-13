import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
from sklearn.preprocessing import LabelEncoder
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 20 countries with climates
countries_coords = {
    "USA": (39.5, -98.35), "Brazil": (-14.2, -51.9), "India": (20.6, 78.9),
    "China": (35.9, 104.2), "France": (46.2, 2.2), "Germany": (51.2, 10.4),
    "UK": (55.4, -3.4), "Australia": (-25.3, 133.8), "Canada": (56.1, -106.3),
    "Mexico": (23.6, -102.5), "Nigeria": (9.1, 8.7), "Kenya": (0.0, 37.9),
    "Argentina": (-38.4, -63.6), "Italy": (41.9, 12.6), "Spain": (40.5, -3.7),
    "Turkey": (38.9, 35.2), "Egypt": (26.8, 30.8), "South Africa": (-30.6, 22.9),
    "Japan": (36.2, 138.3), "Thailand": (15.8, 101.0)
}

country_climates = {
    "Brazil": "tropical", "India": "tropical", "Nigeria": "tropical",
    "Kenya": "tropical", "Thailand": "tropical", "USA": "temperate", 
    "China": "temperate", "Japan": "temperate", "France": "temperate",
    "Germany": "temperate", "UK": "temperate", "Italy": "temperate",
    "Spain": "temperate", "Argentina": "temperate", "Australia": "temperate",
    "South Africa": "temperate", "Canada": "continental", 
    "Mexico": "arid", "Turkey": "temperate", "Egypt": "arid"
}

# Crops highly susceptible to aphids
crops_susceptibility = {
    "Wheat": 0.85, "Barley": 0.80, "Soybean": 0.90, "Maize": 0.75,
    "Cotton": 0.70, "Potato": 0.65, "Cabbage": 0.80, "Lettuce": 0.75,
    "Tomato": 0.70, "Pepper": 0.65, "Apple": 0.60, "Pear": 0.60,
    "Peach": 0.55, "Rose": 0.85, "Chrysanthemum": 0.80
}

def generate_weather_for_risk(climate_zone, month, risk_level):
    if risk_level == "High Risk":
        temp = round(random.uniform(22, 27), 1)
        humidity = round(random.uniform(70, 80), 1)
        rainfall = round(random.uniform(0, 20), 1)
        wind = round(random.uniform(0, 5), 1)
    elif risk_level == "Medium Risk":
        temp = round(random.uniform(18, 30), 1)
        humidity = round(random.uniform(50, 70), 1)
        rainfall = round(random.uniform(20, 60), 1)
        wind = round(random.uniform(5, 12), 1)
    else:  # Low Risk
        if climate_zone == "tropical":
            temp = round(random.uniform(30, 38), 1)
            humidity = round(random.uniform(85, 95), 1)
            rainfall = round(random.uniform(100, 200), 1)
        else:
            temp = round(random.uniform(5, 15), 1)
            humidity = round(random.uniform(30, 50), 1)
            rainfall = round(random.uniform(80, 150), 1)
        wind = round(random.uniform(15, 25), 1)
    return temp, humidity, rainfall, wind

def calculate_aphid_risk(temp, humidity, rainfall, wind, month, crop_susceptibility, historical_infestation):
    # Temperature factor
    if 22 <= temp <= 27:
        temp_factor = 1.0
    elif 18 <= temp < 22 or 27 < temp <= 30:
        temp_factor = 0.7
    else:
        temp_factor = 0.3
    
    # Humidity factor
    if 65 <= humidity <= 80:
        humidity_factor = 1.0
    elif 50 <= humidity < 65 or 80 < humidity <= 85:
        humidity_factor = 0.7
    else:
        humidity_factor = 0.4
    
    # Rainfall factor
    rainfall_factor = 1.0 / (1.0 + 0.03 * rainfall)
    
    # Wind factor
    wind_factor = 1.0 / (1.0 + 0.08 * wind)
    
    # Seasonal factor
    if month in [3, 4, 5]:  # Spring
        season_factor = 1.0
    elif month in [6, 7, 8]:  # Summer
        season_factor = 0.8
    else:
        season_factor = 0.5
    
    base_risk = temp_factor * humidity_factor * rainfall_factor * wind_factor * season_factor
    final_risk = base_risk * crop_susceptibility * (0.6 + 0.4 * historical_infestation)
    return max(0, min(1, final_risk))

def categorize_risk(risk_score):
    if risk_score < 0.3:
        return "Low Risk"
    elif risk_score < 0.7:
        return "Medium Risk"
    else:
        return "High Risk"

def add_derived_features(df):
    df['temp_humidity_interaction'] = df['temperature'] * df['humidity'] / 100
    df['growing_degree_days'] = np.maximum(0, df['temperature'] - 10)
    df['is_spring'] = (df['month'].isin([3, 4, 5])).astype(int)
    return df

# Generate 600 samples (200 per risk category)
records = []
start_date = datetime(2023, 1, 1)

for risk_level in ["Low Risk", "Medium Risk", "High Risk"]:
    for _ in range(200):
        country = random.choice(list(countries_coords.keys()))
        climate = country_climates[country]
        lat, lon = countries_coords[country]
        lat += random.uniform(-1.5, 1.5)
        lon += random.uniform(-1.5, 1.5)
        
        # Control months based on risk
        if risk_level == "High Risk":
            month = random.choice([3, 4, 5])  # Spring
        elif risk_level == "Medium Risk":
            month = random.choice([4, 5, 6, 9])
        else:
            month = random.choice([1, 2, 11, 12])  # Winter
            
        date = start_date + timedelta(days=random.randint(0, 365))
        
        temp, humidity, rainfall, wind = generate_weather_for_risk(climate, month, risk_level)
        crop = random.choice(list(crops_susceptibility.keys()))
        crop_susceptibility_val = crops_susceptibility[crop]
        
        # Control historical infestation
        if risk_level == "High Risk":
            historical_infestation = random.uniform(0.7, 1.0)
        elif risk_level == "Medium Risk":
            historical_infestation = random.uniform(0.4, 0.7)
        else:
            historical_infestation = random.uniform(0.1, 0.4)
        
        aphid_risk = calculate_aphid_risk(temp, humidity, rainfall, wind, month, crop_susceptibility_val, historical_infestation)
        risk_category = categorize_risk(aphid_risk)
        
        records.append({
            "country": country, "climate_zone": climate, "latitude": round(lat, 4), 
            "longitude": round(lon, 4), "date": date.strftime("%Y-%m-%d"), 
            "month": month, "temperature": temp, "humidity": humidity,
            "rainfall": rainfall, "wind_speed": wind, "crop_type": crop, 
            "crop_susceptibility": crop_susceptibility_val,
            "historical_infestation": round(historical_infestation, 3), 
            "aphid_risk": round(aphid_risk, 3), "risk_category": risk_category
        })

# Create DataFrame
df = pd.DataFrame(records)

# Encode categorical variables
le_country = LabelEncoder()
le_climate = LabelEncoder()
le_crop = LabelEncoder()

df['country_encoded'] = le_country.fit_transform(df['country'])
df['climate_encoded'] = le_climate.fit_transform(df['climate_zone'])
df['crop_encoded'] = le_crop.fit_transform(df['crop_type'])

# Add derived features
df = add_derived_features(df)

# Save encoders
encoders = {'country_encoder': le_country, 'climate_encoder': le_climate, 'crop_encoder': le_crop}
joblib.dump(encoders, 'encoders.joblib')

# Save dataset
df.to_csv("aphid_dataset_600.csv", index=False)
print("✅ Dataset created with 600 samples (200 per risk category)")
print(df['risk_category'].value_counts())