import mlflow
import pandas as pd
from sklearn.datasets import fetch_california_housing

# Load model from Model Registry
model = mlflow.pyfunc.load_model(
    "models:/RandomForest/1"
)

# Load sample data
X, y = fetch_california_housing(return_X_y=True, as_frame=True)

sample = X.iloc[[0]]

prediction = model.predict(sample)

print("Input:")
print(sample)

print("\nPrediction:")
print(prediction)