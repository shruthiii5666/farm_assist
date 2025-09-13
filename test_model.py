import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def test_model_fixed():
    # Load test data
    test_df = pd.read_csv('test_data.csv')
    model = joblib.load('aphid_classifier.joblib')
    feature_columns = joblib.load('feature_columns.joblib')
    
    X_test = test_df[feature_columns]
    y_true = test_df['risk_category']
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Check if all classes are predicted
    predicted_classes = np.unique(y_pred)
    true_classes = np.unique(y_true)
    
    print(f"True classes: {true_classes}")
    print(f"Predicted classes: {predicted_classes}")
    
    missing_classes = set(true_classes) - set(predicted_classes)
    if missing_classes:
        print(f"⚠️  Missing predicted classes: {missing_classes}")
    
    accuracy = accuracy_score(y_true, y_pred)
    
    print("=" * 60)
    print("APHID RISK PREDICTION TEST RESULTS")
    print("=" * 60)
    print(f"📊 Accuracy: {accuracy:.2%}")
    
    print("\n📋 Classification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=model.classes_)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=model.classes_, yticklabels=model.classes_)
    plt.title('Confusion Matrix - Aphid Risk Prediction')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.show()
    
    return accuracy

def force_all_predictions():
    """Force the model to make predictions for all classes"""
    model = joblib.load('aphid_classifier.joblib')
    feature_columns = joblib.load('feature_columns.joblib')
    
    # Create synthetic samples to force all predictions
    synthetic_samples = []
    
    # High Risk example
    synthetic_samples.append({
        'temperature': 25.0, 'humidity': 75.0, 'rainfall': 10.0, 
        'wind_speed': 3.0, 'month': 4, 'historical_infestation': 0.9,
        'crop_susceptibility': 0.9, 'country_encoded': 0, 'climate_encoded': 0,
        'crop_encoded': 0, 'temp_humidity_interaction': 18.75, 
        'growing_degree_days': 15.0, 'is_spring': 1
    })
    
    # Medium Risk example  
    synthetic_samples.append({
        'temperature': 22.0, 'humidity': 65.0, 'rainfall': 40.0,
        'wind_speed': 8.0, 'month': 5, 'historical_infestation': 0.6,
        'crop_susceptibility': 0.7, 'country_encoded': 1, 'climate_encoded': 1,
        'crop_encoded': 1, 'temp_humidity_interaction': 14.3,
        'growing_degree_days': 12.0, 'is_spring': 1
    })
    
    # Low Risk example
    synthetic_samples.append({
        'temperature': 8.0, 'humidity': 45.0, 'rainfall': 80.0,
        'wind_speed': 15.0, 'month': 1, 'historical_infestation': 0.3,
        'crop_susceptibility': 0.5, 'country_encoded': 2, 'climate_encoded': 2,
        'crop_encoded': 2, 'temp_humidity_interaction': 3.6,
        'growing_degree_days': 0.0, 'is_spring': 0
    })
    
    print("\n🧪 Synthetic Predictions to Force All Classes:")
    print("-" * 50)
    
    for i, sample in enumerate(synthetic_samples):
        X_synth = pd.DataFrame([sample])[feature_columns]
        prediction = model.predict(X_synth)[0]
        probabilities = model.predict_proba(X_synth)[0]
        
        print(f"Sample {i+1}: {prediction}")
        print(f"Probabilities: {dict(zip(model.classes_, probabilities.round(3)))}")
        print("-" * 30)

if __name__ == "__main__":
    accuracy = test_model_fixed()
    force_all_predictions()
    
    if accuracy >= 0.8:
        print("🎉 SUCCESS! Achieved 80%+ accuracy!")
    else:
        print("⚠️  Accuracy below 80%.")