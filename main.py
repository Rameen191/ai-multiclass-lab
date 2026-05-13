import mlflow
import mlflow.sklearn

from src.preprocessing import load_data, preprocess_data
from src.train import train_random_forest, train_adaboost
from src.evaluate import evaluate_model
from src.utils import save_model


def main():
    # Load and preprocess data
    df = load_data()
    X_train, X_test, y_train, y_test = preprocess_data(df)

    # Random Forest experiment
    with mlflow.start_run(run_name="random_forest"):
        rf_model = train_random_forest(X_train, y_train)
        metrics, _ = evaluate_model(rf_model, X_test, y_test)

        for key, value in metrics.items():
            mlflow.log_metric(key, value)

        mlflow.sklearn.log_model(rf_model, "random_forest_model")
        save_model(rf_model, "models/random_forest.pkl")

    # AdaBoost experiment
    with mlflow.start_run(run_name="adaboost"):
        ab_model = train_adaboost(X_train, y_train)
        metrics, _ = evaluate_model(ab_model, X_test, y_test)

        for key, value in metrics.items():
            mlflow.log_metric(key, value)

        mlflow.sklearn.log_model(ab_model, "adaboost_model")
        save_model(ab_model, "models/adaboost.pkl")

    print("Pipeline executed successfully.")


if __name__ == "__main__":
    main()