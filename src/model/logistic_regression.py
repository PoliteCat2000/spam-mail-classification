import pandas as pd
import numpy as np
from typing import Union
from scipy.sparse import hstack, csr_matrix

from src.model.base import Model
from sklearn.metrics import f1_score


class LogisticRegression(Model):
    def __init__(self, vectorizer=None):
        super().__init__(vectorizer)
        self.T = 0.5

    def sigmoid(self, x):
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.e ** -x)

    def fit(self, X_train_set: pd.Series, y_train_set: pd.Series):
        n = X_train_set.shape[0]
        X_train_transform = self.vectorizer.fit_transform(X_train_set)

        X = hstack([X_train_transform, csr_matrix(np.ones((n, 1), dtype=np.float64))]).tocsr()

        num_iterations = 100_000
        sample_size = 100
        gamma = 0.9
        lr = 0.03

        rng = np.random.default_rng(42)
        theta = rng.standard_normal(X.shape[1]) * 0.01
        v = np.zeros(X.shape[1], dtype=np.float64)

        for i in range(num_iterations):
            idx = rng.integers(0, n, size=sample_size)
            X_batch = X[idx]
            y_sample = y_train_set[idx]

            z = X_batch @ (theta - gamma * v)
            y_pred = self.sigmoid(z)

            err = y_pred - y_sample
            d_theta = (X_batch.T @ err) / sample_size

            v = gamma * v + lr * d_theta
            theta = theta - v

            if i % 10_000 == 0 or i == num_iterations - 1:
                batch_size = 4096
                total_loss = 0.0
                for start in range(0, n, batch_size):
                    end = min(start + batch_size, n)
                    zb = X[start:end] @ theta
                    pb = np.clip(self.sigmoid(zb), 1e-15, 1.0 - 1e-15)
                    yb = y_train_set[start:end]
                    total_loss += -np.sum(yb * np.log(pb) + (1.0 - yb) * np.log(1.0 - pb))
                print(f"Epoch {i:5d} | Loss: {total_loss / n:.4f}")

        self.theta = theta
        return self

    def predict(self, texts: Union[str, list[str], pd.Series]):
        X_test_transform = self.vectorizer.transform(texts)
        X = hstack([X_test_transform, csr_matrix(np.ones((X_test_transform.shape[0], 1), dtype=np.float64))]).tocsr()
        return np.where(self.sigmoid(X @ self.theta) >= self.T, 1, 0)

    def validate(self, X_val, y_val):
        best_T = 0
        best_score = 0

        for T in np.linspace(0.1, 0.9, 11):
            self.T = T
            y_pred = self.predict(X_val)
            score = f1_score(y_val, y_pred)
            if score > best_score:
                best_T = T
                best_score = score

        self.T = best_T

        return best_T, best_score