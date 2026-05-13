from src.preprocessing import load_data, preprocess_data
from src.train import train_random_forest
from src.evaluate import evaluate_model


df = load_data()
X_train, X_test, y_train, y_test = preprocess_data(df)

model = train_random_forest(X_train, y_train)
evaluate_model(model, X_test, y_test)