from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from src.model.base import Model

def evaluate(model: Model, X_test, y_test):
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))
    print(confusion_matrix(y_test, y_pred))
    print(f'Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}')

