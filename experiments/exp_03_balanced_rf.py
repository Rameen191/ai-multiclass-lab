from sklearn.ensemble import RandomForestClassifier

from src.preprocessing import load_data, preprocess_data
from src.evaluate import evaluate_model


df = load_data()
X_train, X_test, y_train, y_test = preprocess_data(df)

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)
evaluate_model(model, X_test, y_test)