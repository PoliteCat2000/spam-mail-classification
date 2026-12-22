from src import config
from src.train import training
from src.train import select_model
from src.data_loader import load_data
from src.evaluate import evaluate
from utils.plotting import create_plt
import joblib

# Sử dụng training(0) để huấn luyện bằng naive bayes (nhanh hơn)
# Sử dụng training(1) để huấn luyện bằng logistic regression (lâu hơn)
# Gỡ comment dòng dưới này để huấn luyện lại từ đầu
# model = select_model(1)
# training(model())
_, test, val = load_data()
X_test, y_test = test['text'], test['label']
X_val, y_val = val['text'], val['label']
model = joblib.load(config.MODEL_PATH)
create_plt(model.loss_history, "Loss values", ['loss'], 'iteration', 'loss')
print("Without validate")
evaluate(model, X_test, y_test)
print("With validate")
model.validate(X_val, y_val)
evaluate(model, X_test, y_test)

print("COMPLETE")