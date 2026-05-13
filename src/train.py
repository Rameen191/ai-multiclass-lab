from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier

from src.config import (
    RF_ESTIMATORS,
    RF_MAX_DEPTH,
    RF_CLASS_WEIGHT,
    AB_ESTIMATORS,
    RANDOM_STATE,
)



def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=RF_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        class_weight=RF_CLASS_WEIGHT,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)
    return model



def train_adaboost(X_train, y_train):
    model = AdaBoostClassifier(
        n_estimators=AB_ESTIMATORS,
        random_state=RANDOM_STATE,
    )

    model.fit(X_train, y_train)
    return model