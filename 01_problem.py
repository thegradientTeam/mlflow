from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris
import pickle
import os

# Load Dataset
X, y = load_iris(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

# Hyperparameters
C = 0.5
max_iter = 5

# Train model
model = LogisticRegression(
    C=C,
    max_iter=max_iter,
)

model.fit(X_train, y_train)

# Evaluation
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("=" * 50)
print("Training Finished")
print("=" * 50)
print(f"Accuracy : {accuracy:.4f}")
print(f"C         : {C}")
print(f"Max Iter  : {max_iter}")

# Save models

os.makedirs("models", exist_ok=True)

model_path = os.path.join("models", "model.pkl")

with open(model_path, "wb") as f:
    pickle.dump(model, f)

print(f"\nModel saved to {model_path}")