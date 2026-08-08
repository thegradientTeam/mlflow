from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import tempfile
import os

import mlflow
import mlflow.sklearn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)



# Experiment
mlflow.set_experiment("Iris Classification Demo")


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


# Start MLflow Run
with mlflow.start_run():

    
    # Log Parameters
    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_param("C", C)
    mlflow.log_param("max_iter", max_iter)
    mlflow.log_param("dataset", "iris")
    # mlflow.log_params({
    #     'C': C,
    #     'max iteration': max_iter
    # })
    
    # Train
    model = LogisticRegression(
        C=C,
        max_iter=max_iter,
    )

    model.fit(X_train, y_train)

    
    # Predict
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test,
        predictions,
        average="macro",
    )
    recall = recall_score(
        y_test,
        predictions,
        average="macro",
    )

    
    # Log Metrics
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)

    
    # Save Confusion Matrix
    cm = confusion_matrix(y_test, predictions)

    disp = ConfusionMatrixDisplay(cm)
    disp.plot()


    with tempfile.TemporaryDirectory() as tmpdir:
        figure_path = os.path.join(tmpdir, "confusion_matrix.png")

        plt.savefig(figure_path)
        plt.close()

        mlflow.log_artifact(figure_path)

    
    # Save Model
    mlflow.sklearn.log_model(
        sk_model=model,
        name="logistic_regression",
        serialization_format='pickle'
    )

    print("=" * 50)
    print("Training Finished")
    print("=" * 50)
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")