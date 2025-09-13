import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv('aphid_dataset_600.csv')

# Check if we have all 3 classes
unique_classes = df['risk_category'].unique()
print(f"Classes in dataset: {unique_classes}")

if len(unique_classes) != 3:
    print("❌ ERROR: Dataset doesn't have all 3 risk categories!")
    print("Please regenerate your dataset with Low Risk, Medium Risk, and High Risk samples")
    exit()

# Feature columns
feature_columns = [
    'temperature', 'humidity', 'rainfall', 'wind_speed', 'month',
    'historical_infestation', 'crop_susceptibility',
    'country_encoded', 'climate_encoded', 'crop_encoded',
    'temp_humidity_interaction', 'growing_degree_days', 'is_spring'
]

X = df[feature_columns]
y = df['risk_category']

# Split data (80% train, 20% test) - STRATIFIED to keep all classes
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"Training set classes: {y_train.unique()}")
print(f"Test set classes: {y_test.unique()}")

# Train model with class_weight to handle any imbalance
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=3,
    min_samples_leaf=1,
    class_weight='balanced',  # This ensures all classes are considered
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Check what classes the model learned
print(f"Model classes: {model.classes_}")

# Save model and feature columns
joblib.dump(model, 'aphid_classifier.joblib')
joblib.dump(feature_columns, 'feature_columns.joblib')

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"✅ Model trained with {accuracy:.2%} accuracy")
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))  # Add zero_division parameter

# Save test data
test_df = df.loc[X_test.index].copy()
test_df.to_csv('test_data.csv', index=False)
print("✅ Test data saved")