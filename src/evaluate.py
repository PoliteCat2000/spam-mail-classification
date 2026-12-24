from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report, precision_score, recall_score
from src.model.base import Model

def evaluate(y_test, y_pred):
    print(f'\tAccuracy: {accuracy_score(y_test, y_pred):.3f}')
    print(f'\tF1-score: {f1_score(y_test, y_pred):.3f}')
    print(f'\tRecall score: {recall_score(y_test, y_pred):.3f}')
    print(f'\tPrecision score: {precision_score(y_test, y_pred):.3f}')
    print(f'\tConfusion matrix: ', '\n', confusion_matrix(y_test, y_pred))
    print(f'\tClassification report: ', '\n',
          classification_report(y_test, y_pred, target_names=['ham', 'spam']))
    print('\n')

