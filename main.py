from src import data_loader as dl, train, config, evaluate as eval

train_set, test_set, val_set = dl.load_data()

nb = train.select_model(0)
lg = train.select_model(1)
blg = train.select_model(2)

model_list = list()
model_list.append(train.train(nb(), train_set, config.NAIVE_BAYES))
model_list.append(train.train_and_validate(lg(), train_set, val_set, config.LOGISTIC_REGRESSION))
model_list.append(train.train(blg(), train_set, config.BETTER_LOGISTIC_REGRESSION))

X_test, y_test = dl.return_X_y(test_set)
model_names = ['Naive Bayes', 'Logistic Regression', 'B_Logistic Regression']
for i, model in enumerate(model_list):
    y_pred = model.predict(X_test)
    print("Classification result of " + model_names[i])
    eval.evaluate(y_test, y_pred)