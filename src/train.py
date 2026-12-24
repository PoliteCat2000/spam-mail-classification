import joblib

from src import config
from src.model.base import Model
from src.data_loader import load_data
from src.model.naive_bayes import NaiveBayes
from src.model.logistic_regression import LogisticRegression, BetterLogisticRegression


def select_model(selection: int):
    dict_model = {
        0: NaiveBayes,
        1: LogisticRegression,
        2: BetterLogisticRegression
    }
    try:
        model_class = dict_model[selection]
    except KeyError:
        print("Invalid selection!")
        return None
    return model_class

def training(model: Model):
    train, _, _ = load_data()
    X_train, y_train = train['text'], train['label']
    model.fit(X_train, y_train)
    config.MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)
    return model

def training_and_validate(model: Model):
    train, _, val = load_data()
    X_train, y_train = train['text'], train['label']
    X_val, y_val = val['text'], val['label']
    model.fit_validate(X_train, y_train, X_val, y_val)
    config.MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)
    return model