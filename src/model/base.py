from typing import Union
import pandas as pd
from src.features import BagOfWords

class Model:
    def __init__(self, vectorizer=None):
        self.vectorizer = vectorizer or BagOfWords()


    def fit(self, X_train_set: pd.Series, y_train_set: pd.Series):
        raise NotImplementedError

    def predict(self, texts: Union[str, list[str], pd.Series]):
        raise NotImplementedError

    def tune_threshold(self, X_val, y_val):
        raise NotImplementedError

    def fit_with_history(self, X_train_set: pd.Series, y_train_set: pd.Series, X_val_set: pd.Series, y_val_set: pd.Series):
        raise NotImplementedError