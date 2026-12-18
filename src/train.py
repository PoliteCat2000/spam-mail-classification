import joblib

from src import config
from src.model.base import Model
from src.data_loader import load_data
from src.model.naive_bayes import NaiveBayes
from src.model.logistic_regression import LogisticRegression

def select_model(selection: int) -> Model | None:
    dict_model = {
        0: NaiveBayes,
        1: LogisticRegression
    }
    try:
        model_class = dict_model[selection]
    except KeyError:
        print("Invalid selection!")
        return None
    return model_class()

def training(model_selection: int):
    model = select_model(model_selection)
    train, test, val = load_data()
    X_train, y_train = train['text'], train['label']
    model.fit(X_train, y_train)
    config.MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)
    return model
