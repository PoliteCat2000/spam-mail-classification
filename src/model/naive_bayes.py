import pandas as pd
import numpy as np
from typing import Union
from src.model.base import Model
from scipy.special import expit
from sklearn.metrics import f1_score

class NaiveBayes(Model):
    def __init__(self, vectorizer=None):
        super().__init__(vectorizer)
        self.T = 0.5

    def fit(self, X_train_set: pd.Series, y_train_set: pd.Series):
        '''
        Huấn luyện sử dụng mô hình Naive Bayes, sử dụng BagOfWord nếu không có vectorizer truyền vào.
        Mô hình được huấn luyện theo công thức tính được đề cập trong file model/README.md
        :param X_train_set: pd.Series
        :param y_train_set: pd.Series
        :return: self
        '''
        X_train = self.vectorizer.fit_transform(X_train_set)
        alpha = 1
        vocab_size = X_train.shape[1]

        ham_mask = (y_train_set == 0).to_numpy()
        spam_mask = (y_train_set == 1).to_numpy()

        total_ham_tokens = X_train[ham_mask].sum()
        total_spam_tokens = X_train[spam_mask].sum()
        ham_fq = X_train[ham_mask].sum(axis=0)
        spam_fq = X_train[spam_mask].sum(axis=0)
        word_probs_ham = (ham_fq + alpha) / (total_ham_tokens + alpha * vocab_size)
        word_probs_spam = (spam_fq + alpha) / (total_spam_tokens + alpha * vocab_size)
        self._word_probs_ham = np.asarray(word_probs_ham).ravel()
        self._word_probs_spam = np.asarray(word_probs_spam).ravel()
        self._prior_ham = (y_train_set == 0).mean()
        self._prior_spam = (y_train_set == 1).mean()
        return self

    def predict(self, texts: Union[str, list[str], pd.Series]):
        '''
        Dự đoán nhãn cho văn bản hoặc danh sách văn bản truyền vào.
        Công thức dự đoán được đề cập trong file model/README.md
        :param texts: str, list[str], pd.Series
        :return: np.ndarray
        '''
        X_test_transform = self.vectorizer.transform(texts)
        log_probs_ham = X_test_transform @ np.log(self._word_probs_ham) + np.log(self._prior_ham)
        log_probs_spam = X_test_transform @ np.log(self._word_probs_spam) + np.log(self._prior_spam)
        return np.where(expit(log_probs_spam - log_probs_ham) >= self.T, 1, 0)

    def tune_threshold(self, X_val: pd.Series, y_val: pd.Series):
        '''
        Tinh chỉnh ngưỡng quyết định T cho mô hình.
        Công thức tính giá trị xác suất được đề cập trong file model/README.md
        :param X_val: pd.Series
        :param y_val: pd.Series
        :return: best_T, best_score
        '''
        best_T = 0
        best_score = 0

        for T in np.linspace(0.0, 1.0, 21):
            self.T = T
            y_pred = self.predict(X_val)
            score = f1_score(y_val, y_pred)
            if score > best_score:
                best_T = T
                best_score = score

        self.T = best_T
        return best_T, best_score