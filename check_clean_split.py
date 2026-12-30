"""Measure the overlap in the notebook's split and re-evaluate the selected model.

The notebook calls train_test_split on the full data twice, so its test rows are
also training rows. This script counts them, then scores the same model on
separate training and test sets.

Needs scikit-learn, pandas and imbalanced-learn.
Run from the repository folder: python check_clean_split.py
"""
import numpy as np
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

data = pd.read_csv("data/BankChurners.csv")
y = (data["Attrition_Flag"] == "Attrited Customer").astype(int)
X = data.drop(columns=["Attrition_Flag", "CLIENTNUM"]).replace("abc", np.nan)


def encode(X_fit, X_apply):
    """Fill missing categories and one-hot encode, learning only from X_fit."""
    cats = X_fit.select_dtypes(exclude=np.number).columns
    modes = X_fit[cats].mode().iloc[0]
    fit = pd.get_dummies(X_fit.fillna(modes), drop_first=True)
    apply = pd.get_dummies(X_apply.fillna(modes), drop_first=True)
    return fit, apply.reindex(columns=fit.columns, fill_value=False)


def score(X_train, y_train, X_test, y_test):
    X_train, X_test = encode(X_train, X_test)
    X_res, y_res = RandomUnderSampler(random_state=1).fit_resample(X_train, y_train)
    model = GradientBoostingClassifier(
        init=AdaBoostClassifier(random_state=1), n_estimators=75, learning_rate=0.1,
        subsample=0.5, max_features=0.5, random_state=1,
    ).fit(X_res, y_res)
    pred = model.predict(X_test)
    return recall_score(y_test, pred), precision_score(y_test, pred), f1_score(y_test, pred)


X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=1)
X_test, X_val, y_test, y_val = train_test_split(X, y, test_size=0.25, random_state=1)
print(f"Test rows also in training:       {X_test.index.isin(X_train.index).sum()} of {len(X_test)}")
print(f"Validation rows also in training: {X_val.index.isin(X_train.index).sum()} of {len(X_val)}")
print("Notebook split:   recall %.3f  precision %.3f  F1 %.3f" % score(X_train, y_train, X_test, y_test))

runs = []
for seed in range(5):
    a, b, c, d = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    runs.append(score(a, c, b, d))
print("Clean split mean: recall %.3f  precision %.3f  F1 %.3f" % tuple(np.mean(runs, axis=0)))
