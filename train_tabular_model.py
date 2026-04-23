# train_tabular_models.py
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split

os.makedirs('models', exist_ok=True)

print("Training Soil Analysis (Crop Recommendation) Model...")
# 1. Synthetic Soil Data (N, P, K, pH, Rainfall -> Crop)
soil_data = pd.DataFrame({
    'N': np.random.randint(0, 140, 1000),
    'P': np.random.randint(5, 145, 1000),
    'K': np.random.randint(5, 205, 1000),
    'pH': np.random.uniform(4.5, 8.5, 1000),
    'Rainfall': np.random.uniform(50, 300, 1000),
    'Crop': np.random.choice(['Rice', 'Maize', 'Cotton', 'Sugarcane', 'Wheat'], 1000)
})

X_soil = soil_data[['N', 'P', 'K', 'pH', 'Rainfall']]
y_soil = soil_data['Crop']

rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
rf_classifier.fit(X_soil, y_soil)
pickle.dump(rf_classifier, open('models/soil_model.pkl', 'wb'))
print("Soil model saved!\n")

print("Training Yield Prediction Model...")
# 2. Synthetic Yield Data (Crop Area, Rainfall -> Yield in Tonnes)
yield_data = pd.DataFrame({
    'Area_Hectares': np.random.uniform(1, 50, 1000),
    'Rainfall_mm': np.random.uniform(50, 300, 1000),
})
# Yield formula for synthetic data: Area * 2.5 + (Rainfall factor) + noise
yield_data['Yield_Tonnes'] = (yield_data['Area_Hectares'] * 2.5) + (yield_data['Rainfall_mm'] * 0.1) + np.random.normal(0, 2, 1000)

X_yield = yield_data[['Area_Hectares', 'Rainfall_mm']]
y_yield = yield_data['Yield_Tonnes']

dt_regressor = DecisionTreeRegressor(random_state=42)
dt_regressor.fit(X_yield, y_yield)
pickle.dump(dt_regressor, open('models/yield_model.pkl', 'wb'))
print("Yield model saved!")