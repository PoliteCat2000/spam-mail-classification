from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = BASE_DIR / 'data' / 'raw' / 'train.csv'
TEST_PATH = BASE_DIR / 'data' / 'raw' / 'test.csv'
VAL_PATH = BASE_DIR / 'data' / 'raw' / 'val.csv'
MODEL_PATH = BASE_DIR / 'models' / 'spam_model.joblib'
FIG_PATH = BASE_DIR / 'figures'
TEST_SIZE = 0.2
RANDOM_STATE = 42


