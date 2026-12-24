import pandas as pd
import numpy as np
from typing import Union
from scipy.sparse import hstack, csr_matrix
from src.model.base import Model
from sklearn.metrics import f1_score
from scipy.special import expit
from scipy.optimize import minimize

def loss_and_grad(theta, X, y, l2_lambda):
    return _loss(theta, X, y, l2_lambda), _grad(theta, X, y, l2_lambda)

def _loss(theta, X, y, l2_lambda):
    z = X @ theta
    w = theta[:-1]
    return np.mean(np.logaddexp(0, z) - y * z) + 0.5 * l2_lambda * np.dot(w, w)

def _grad(theta, X, y, l2_lambda):
    z = X @ theta
    w = theta[:-1]
    p = expit(z)
    grad = (X.T @ (p - y)) / X.shape[0]
    grad[:-1] += l2_lambda * w
    return grad


class LogisticRegression(Model):
    def __init__(self, vectorizer=None,
                 num_iterations:int=10_000,
                 sample_size:int=200,
                 log_every=10):
        super().__init__(vectorizer)
        self.theta = None
        self.T = 0.5
        self.num_iterations = num_iterations
        self.sample_size = sample_size
        self.log_every = log_every
        self.loss_train_history = list()
        self.loss_val_history = list()

    def fit(self, X_train_set: pd.Series, y_train_set: pd.Series):
        '''
        Huấn luyện mô hình Logistic Regression, sử dụng BagOfWord nếu không có vectorizer truyền vào.
        Công thức tính trọng số theta cho mỗi vòng lặp được đề cập trong file model/README.md
        :param X_train_set: pd.Series
        :param y_train_set: pd.Series
        :return: self
        '''
        n = X_train_set.shape[0]
        X_train_transform = self.vectorizer.fit_transform(X_train_set)
        y = np.asarray(y_train_set, dtype=np.float64)

        X = hstack([X_train_transform, csr_matrix(np.ones((n, 1), dtype=np.float64))]).tocsr()
        gamma = .7
        lr0 = .1
        reg_lambda = 1e-4
        lr_decay = 1e-4

        rng = np.random.default_rng(42)
        theta = rng.standard_normal(X.shape[1]) * 0.01
        v = np.zeros(X.shape[1], dtype=np.float64)

        for i in range(self.num_iterations):
            lr = lr0 / (1 + lr_decay * i)
            idx = rng.integers(0, n, size=self.sample_size)
            Xb, yb = X[idx], y[idx]

            theta_look = theta - gamma * v
            grad = _grad(theta_look, Xb, yb, reg_lambda)

            v = gamma * v + lr * grad
            theta = theta - v

            if i % self.log_every == 0 or i == self.num_iterations - 1:
                self.loss_train_history.append((i, _loss(theta, X, y, reg_lambda)))

        self.theta = theta
        return self

    def fit_with_history(self, X_train_set: pd.Series, y_train_set: pd.Series, X_val_set: pd.Series, y_val_set: pd.Series):
        '''
        Huấn luyện mô hình Logistic Regression, có lưu lịch sử loss trên tập train và validate trong quá trình huấn luyện
        :param X_train_set: pd.Series
        :param y_train_set: pd.Series
        :param X_val_set: pd.Series
        :param y_val_set: pd.Series
        :return: self
        '''
        n_train = X_train_set.shape[0]
        n_val = X_val_set.shape[0]
        X_train_transform = self.vectorizer.fit_transform(X_train_set)
        y_train = np.asarray(y_train_set, dtype=np.float64)
        X_val_transform = self.vectorizer.transform(X_val_set)
        y_val = np.asarray(y_val_set, dtype=np.float64)

        X_train = hstack([X_train_transform, csr_matrix(np.ones((n_train, 1), dtype=np.float64))]).tocsr()
        X_val = hstack([X_val_transform, csr_matrix(np.ones((n_val, 1), dtype=np.float64))]).tocsr()

        gamma = .7
        lr0 = .1
        reg_lambda = 1e-4
        lr_decay = 1e-4

        rng = np.random.default_rng(42)
        theta = rng.standard_normal(X_train.shape[1]) * 0.01
        v = np.zeros(X_train.shape[1], dtype=np.float64)

        for i in range(self.num_iterations):
            lr = lr0 / (1 + lr_decay * i)
            idx = rng.integers(0, n_train, size=self.sample_size)
            Xb, yb = X_train[idx], y_train[idx]

            theta_look = theta - gamma * v
            grad = _grad(theta_look, Xb, yb, reg_lambda)

            v = gamma * v + lr * grad
            theta = theta - v

            if i % self.log_every == 0 or i == self.num_iterations - 1:
                self.loss_train_history.append((i, _loss(theta, X_train, y_train, reg_lambda)))
                self.loss_val_history.append((i, _loss(theta, X_val, y_val, reg_lambda)))

        self.theta = theta
        return self


    def predict(self, texts: Union[str, list[str], pd.Series]):
        '''
        Dự đoán nhãn cho văn bản hoặc danh sách văn bản truyền vào.
        Công thức dự đoán nhãn được đề cập trong file model/README.md
        :param texts: str, list[str], pd.Series
        :return: np.ndarray
        '''
        X_test_transform = self.vectorizer.transform(texts)
        X = hstack([X_test_transform, csr_matrix(np.ones((X_test_transform.shape[0], 1), dtype=np.float64))]).tocsr()
        return np.where(expit(X @ self.theta) >= self.T, 1, 0)

    def tune_threshold(self, X_val, y_val):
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

class BetterLogisticRegression(LogisticRegression):
    def __init__(self, vectorizer=None, num_iterations: int = 10_000, sample_size: int = 100):
        super().__init__(vectorizer, num_iterations, sample_size)

    def fit(self, X_train_set: pd.Series, y_train_set: pd.Series):
        '''
        Huấn luyện mô hình Logistic Regression, sử dụng BagOfWord nếu không có vectorizer truyền vào.
        Sử dụng phương thức minimize của Scipy, thuật toán tối ưu L-BFGS-B.
        Công thức tính trọng số theta cho mỗi vòng lặp được đề cập trong file model/README.md
        :param X_train_set: pd.Series
        :param y_train_set: pd.Series
        :return: self
        '''
        n = X_train_set.shape[0]
        X_train_transform = self.vectorizer.fit_transform(X_train_set)
        y = np.asarray(y_train_set, dtype=np.float64)
        X = hstack([X_train_transform, csr_matrix(np.ones((n, 1), dtype=np.float64))]).tocsr()

        res = minimize(
            loss_and_grad,
            x0=np.zeros(X.shape[1]),
            args=(X, y, 1.0 / n),
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": self.num_iterations
            }
        )

        self.theta = res.x
        return self

    def fit_with_history(self, X_train_set: pd.Series, y_train_set: pd.Series, X_val_set: pd.Series, y_val_set: pd.Series):
        raise NotImplementedError
