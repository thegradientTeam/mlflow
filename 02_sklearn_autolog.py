from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
import mlflow

# mlflow config
mlflow.set_experiment("sklearn autoglo")

mlflow.autolog()
# Dataset
X, y = load_iris(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)


# Hyperparameters
C = 1.0
max_iter = 5

model = LogisticRegression(
    C=C,
    max_iter=max_iter,
)

model.fit(X_train, y_train)