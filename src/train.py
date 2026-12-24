import joblib

from src import config
from src.model.base import Model
from src.model.naive_bayes import NaiveBayes
from src.model.logistic_regression import LogisticRegression, BetterLogisticRegression
from src.data_loader import return_X_y as r_X_y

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

def train(model: Model, train_set, model_path=config.MODEL_PATH):
    X_train, y_train = r_X_y(train_set)
    model.fit(X_train, y_train)
    config.MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, model_path)
    return model

def train_and_validate(model: Model, train_set, val_set, model_path=config.MODEL_PATH):
    X_train, y_train = r_X_y(train_set)
    X_val, y_val = r_X_y(val_set)
    model.fit_with_history(X_train, y_train, X_val, y_val)
    config.MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, model_path)
    return model