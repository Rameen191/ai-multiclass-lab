from pathlib import Path

# Project root folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = BASE_DIR / "data" / "raw" / "DryBeanDataset.csv"

# Train-test split
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Random Forest parameters
RF_ESTIMATORS = 200
RF_MAX_DEPTH = 10
RF_CLASS_WEIGHT = "balanced"

# AdaBoost parameters
AB_ESTIMATORS = 100