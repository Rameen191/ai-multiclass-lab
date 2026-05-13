from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)



def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test,
            predictions,
            average="weighted",
        ),
        "recall": recall_score(
            y_test,
            predictions,
            average="weighted",
        ),
        "f1_score": f1_score(
            y_test,
            predictions,
            average="weighted",
        ),
    }

    cm = confusion_matrix(y_test, predictions)

    print("Accuracy:", metrics["accuracy"])
    print("Precision:", metrics["precision"])
    print("Recall:", metrics["recall"])
    print("F1 Score:", metrics["f1_score"])
    print("Confusion Matrix:\n", cm)

    return metrics, cm