# Thera Bank: Predicting Credit Card Churn

A model that flags credit card customers likely to leave, built on a dataset where only 16% of customers did. Gradient Boosting trained on undersampled data finds **about 95% of churners with 76% precision** on a clean test split.

> **Context:** Project for the Model Tuning module of my Applied Data Science programme. Thera Bank is a simulated bank. The data covers 10,127 customers, of whom 1,627 (16.1%) closed their account.
>
> **Correction:** the notebook reports test recall of 0.976, but all of its test rows were also in the training data. The figures above come from a clean split. See [Test set overlap](#correction-test-set-overlap).

---

## The problem

Missing a customer who is about to leave costs the bank more than contacting one who was going to stay. The model is therefore chosen on **recall**: the share of real churners it finds.

---

## What I built

1. **Preparation:** marked invalid income values as missing, filled missing categories with the most frequent value, one-hot encoded categories and removed the customer ID.
2. **Five models on three versions of the training data:** Logistic Regression, Bagging, Gradient Boosting, AdaBoost and XGBoost.
3. **Tuning:** `RandomizedSearchCV` for AdaBoost and Gradient Boosting.
4. **A scikit-learn pipeline** that joins imputation, encoding and a classifier.

### Validation recall

| Model | Original data | SMOTE oversampled | Undersampled |
|---|---|---|---|
| Logistic Regression | 0.410 | 0.795 | 0.830 |
| Bagging | 0.844 | 0.864 | 0.941 |
| AdaBoost | 0.822 | 0.864 | 0.956 |
| Gradient Boosting | 0.849 | 0.914 | 0.968 |
| XGBoost | 0.919 | 0.928 | 0.970 |

### Second round

| Model | Trained on | Validation recall | Precision | F1 |
|---|---|---|---|---|
| **Gradient Boosting (selected)** | Undersampled | **0.963** | 0.750 | 0.843 |
| AdaBoost, 110 trees of depth 2 | Original | 0.884 | 0.923 | 0.903 |
| AdaBoost, 10 trees of depth 1 | Original | 0.647 | 0.851 | 0.735 |
| Gradient Boosting, learning rate 0.01 | Original | 0.622 | 0.890 | 0.733 |

The third row is labelled "undersampled" in the notebook, but the code trains it on the original data.

---

## Correction: test set overlap

The notebook splits the full dataset twice instead of splitting it once and then dividing the remainder. As a result, **all 7,595 test rows and 506 of the 2,532 validation rows were also available for training**. I repeated the selected model with separate training and test sets using [`check_clean_split.py`](./check_clean_split.py):

| Evaluation | Recall | Precision | F1 |
|---|---|---|---|
| Notebook test set (overlaps training) | 0.976 | 0.771 | 0.861 |
| Clean 75/25 split, mean of five seeds | **0.952** | **0.763** | **0.847** |

The score falls slightly and the conclusion holds.

---

## What I learned

- **Undersampling gave the best recall for all five models.** Balancing the classes mattered more than the choice of algorithm.
- **Behaviour predicts churn better than demographics.** The most important features are total transaction amount, transaction count and revolving balance. Gender, education, income and card type contribute almost nothing.
- **There is a real precision cost.** At 76% precision, about one in four flagged customers was not going to leave.

---

## Limitations

- **The search results were not used in full.** The final settings differ from the best ones the search found.
- **The pipeline at the end is a demonstration.** It uses XGBoost with fixed settings, not the selected Gradient Boosting model, and it is not evaluated.
- **One table in the notebook repeats the training results** under a "validation" heading. The tables above use the individual validation outputs.
- **The notebook was saved as a single text cell,** so it can be read on GitHub but not run as it is.

**Next steps:** correct the split in the notebook, use the tuned settings, put the selected model in the pipeline, and choose the decision threshold from the cost of a retention offer.

---

## Repository structure

```
Credit-Card-Churn-Prediction/
├── README.md
├── Credit_Card_Users_Churn_Prediction.ipynb
├── check_clean_split.py      # repeats the evaluation without overlap
├── data/BankChurners.csv
└── requirements.txt
```
