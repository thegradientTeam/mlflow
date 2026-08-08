from pathlib import Path

import mlflow
import mlflow.sklearn
import optuna

from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


# Experiment
mlflow.set_experiment("California Housing - Optuna")

# Dataset
X, y = fetch_california_housing(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)


# Optuna Objective
def objective(trial):

    n_estimators = trial.suggest_int("n_estimators", 50, 300)

    max_depth = trial.suggest_int("max_depth", 3, 30)

    min_samples_split = trial.suggest_int("min_samples_split", 2, 20)

    min_samples_leaf = trial.suggest_int( "min_samples_leaf", 1, 10)

    max_features = trial.suggest_float("max_features", 0.3, 1.0)

    with mlflow.start_run(
        nested=True,
        run_name=f"Trial {trial.number}",
    ):

        mlflow.log_params(
            {
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "min_samples_split": min_samples_split,
                "min_samples_leaf": min_samples_leaf,
                "max_features": max_features,
            }
        )

        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=42,
            n_jobs=-1,
        )

        model.fit(X_train, y_train)

        prediction = model.predict(X_test)

        rmse = root_mean_squared_error(
            y_test,
            prediction,
        )

        mae = mean_absolute_error(
            y_test,
            prediction,
        )

        r2 = r2_score(
            y_test,
            prediction,
        )

        mlflow.log_metrics(
            {
                "rmse": rmse,
                "mae": mae,
                "r2": r2,
            }
        )

        mlflow.sklearn.log_model(model, name="random_forest", serialization_format='pickle')

        return rmse



with mlflow.start_run(run_name="Optuna Optimization"):

    study = optuna.create_study(direction="minimize")

    study.optimize(
        objective,
        n_trials=20,
    )

    mlflow.log_params(study.best_params)

    mlflow.log_metric(
        "best_rmse",
        study.best_value,
    )

    print("=" * 60)
    print("Optimization Finished")
    print("=" * 60)

    print("\nBest RMSE")
    print(study.best_value)

    print("\nBest Parameters")
    for k, v in study.best_params.items():
        print(f"{k:20}: {v}")