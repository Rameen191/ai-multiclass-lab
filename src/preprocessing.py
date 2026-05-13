import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.config import DATA_PATH, TEST_SIZE, RANDOM_STATE


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df



def preprocess_data(df):
    # Encode target labels
    encoder = LabelEncoder()
    df["Class"] = encoder.fit_transform(df["Class"])

    # Features and target
    X = df.drop("Class", axis=1)
    y = df["Class"]
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test