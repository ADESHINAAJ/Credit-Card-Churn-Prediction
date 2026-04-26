# Project: Credit Card Customer Churn Prediction for Thera Bank

> **Context:** Project for the Model Tuning / Advanced Machine Learning module of my Applied Data Science program. Thera Bank — a simulated retail bank — was watching its credit-card portfolio shrink and asked the data team to figure out *which* customers were about to attrit so the retention team could intervene before the card was actually canceled. Credit-card revenue is a meaningful chunk of a bank's fee income (annual fees, interchange, balance-transfer fees, late-payment fees), so each retained customer is worth real money. The dataset contains roughly 10,000 customers with demographics (age, income, education, marital status), product holdings (number of relationships, card category), and behavioral signals (transaction count and amount, revolving balance, utilization ratio, months inactive). I use this project to talk about real-world imbalanced classification — what changes when only ~16% of your training labels are the class you actually care about — and about the discipline of comparing many models across multiple data treatments before committing to one.

---

## The problem

Thera Bank was losing credit-card customers at a pace that was starting to dent fee revenue. The retention team had no systematic way to know *who* was likely to leave — they were either reacting after a cancellation request came in (too late) or running blanket retention campaigns at the entire customer base (expensive and noisy). The business needed a model that could score every active cardholder on churn risk, so retention spend could be focused on the customers actually about to walk. The class imbalance was the catch: only ~16% of historical customers were "Attrited," so naive models defaulted to predicting "Existing" for everyone and looked accurate while being useless.

---

## What I built

I built an end-to-end imbalanced-classification pipeline on ~10,000 Thera Bank credit-card customers and walked it through three deliberate stages:

- **EDA + preprocessing** — univariate and bivariate exploration of all features, outlier detection, missing-value imputation (median for numerical, mode for categorical), and one-hot encoding of categorical variables.
- **A 7-model bake-off across 3 data treatments** — fit Logistic Regression, Decision Tree, Random Forest, Bagging, AdaBoost, Gradient Boosting, and XGBoost on (1) the original imbalanced training set, (2) a SMOTE-oversampled version, and (3) a random-undersampled version. That's 21 model fits, each scored on the same held-out validation set, optimized for recall on the "Attrited" class.
- **Hyperparameter tuning of the two strongest performers** — RandomizedSearchCV on AdaBoost and Gradient Boosting, each tuned on both the original and undersampled training data, again scored on recall.
- **Final model packaged as an sklearn Pipeline** — combining preprocessing (imputation → encoding → scaling) with the tuned estimator, so a downstream caller passes raw customer rows in and gets churn probabilities out, with no manual preprocessing required.

---

## Technical choices (and why)

- **Recall as the primary metric, not accuracy or F1** — A false negative (a churner we miss) costs the bank a recurring revenue stream; a false positive (a stable customer flagged for retention) costs a one-time discount or call. Recall directly minimizes the expensive error.
- **Three data treatments rather than just one** — Different models react differently to class imbalance. SMOTE helps tree-based models that are sensitive to class proportion, undersampling helps boosting algorithms that overfit on the noise SMOTE introduces. Running all three lets the data tell you which combination wins rather than guessing.
- **RandomizedSearchCV over GridSearchCV** — On large hyperparameter spaces (n_estimators × learning_rate × max_depth × subsample, etc.), random search reaches a near-optimal point in a fraction of the wall-clock time and rarely loses meaningful performance.
- **Pipeline at the end, not just a fit estimator** — Wrapping preprocessing and the model together prevents the classic deployment bug where production code applies preprocessing slightly differently from training code.
- **Tree ensembles preferred over single models** — Customer behavior has strong feature interactions (e.g., low transaction count *combined with* low revolving balance is a much stronger churn signal than either alone), and tree ensembles capture those interactions natively without manual feature engineering.

---

## The outcome

- **Tuned AdaBoost on undersampled data was the winner** — highest recall on the Attrited class on the held-out test set, with precision still high enough to keep the false-positive rate manageable for the retention team.
- **Top predictive features**: `Total_Trans_Ct` (number of transactions in the last year), `Total_Trans_Amt` (total dollars transacted), `Total_Revolving_Bal` (revolving balance), `Total_Relationship_Count` (number of products held with the bank), and `Months_Inactive_12_mon`. Customers with low transaction count *and* low revolving balance and only one product with the bank were the highest-risk cluster.
- **Actionable retention rules derived from feature importances** — gave the retention team a simple decision rule: any customer with `Total_Trans_Ct` below the 25th percentile *and* `Total_Relationship_Count` ≤ 2 should be in the priority outreach queue this month.
- **Pipeline ready for batch scoring** — single `pipeline.predict_proba(X)` call returns churn probabilities for any number of customers; intended to be run nightly against the active-customer table.

---

## What failed or what you tried

- **Logistic Regression couldn't capture the non-linear interactions** — even with scaling, recall on the Attrited class capped well below the tree-based models. Useful as a baseline; not a contender.
- **Untuned XGBoost on the original imbalanced data was overfit** — train recall near 1.0, validation recall noticeably worse. The class imbalance let it find shortcut splits that didn't generalize. Tuning helped, but it never overtook tuned AdaBoost on this dataset.
- **SMOTE alone underperformed undersampling for boosting models** — counter-intuitive but consistent with what's reported in the imbalanced-data literature: SMOTE's synthetic minority points add noise that boosting algorithms latch onto. Random undersampling kept things cleaner.
- **First training/test split leaked customer IDs** — caught it in a sanity check and dropped `CLIENTNUM` before splitting, since IDs carry no signal but inflate apparent performance if the model finds spurious patterns in them.

---

## Production and scale thinking

- **Deployment plan**: Batch scoring service, run nightly against the active credit-card customer table. Output is a CSV (or table write-back) of `customer_id`, `churn_probability`, `top_3_contributing_features`. Retention team consumes this in their existing CRM dashboard.
- **Latency**: Not a concern — batch job, ~10K rows scored in seconds.
- **Monitoring**: Track three things on a weekly cadence — (1) the distribution of predicted probabilities (alerts if it drifts), (2) the precision/recall on the cohort of customers who actually attrited last month (alerts if recall degrades), and (3) the feature distribution on incoming data (alerts if `Total_Trans_Ct` or any other top feature shifts noticeably from training).
- **Retraining**: Quarterly, on the most recent 12 months of customer data. Customer behavior shifts (especially after rate changes or new card products), so a model trained 18 months ago will quietly decay.
- **Pairing with retention experimentation**: Long-term, this model becomes most valuable when paired with an A/B test of retention offers — score predicted-churners, randomize them across offer variants, and measure which intervention actually moves the needle.

---

## Links

- GitHub: [Credit Card Churn Prediction](https://github.com/ADESHINAAJ/credit-card-churn-prediction)
- Dataset: Thera Bank credit-card customer data (~10K customers, 21 features)

---

## Executive Summary

> I built a credit-card churn classifier on roughly 10,000 Thera Bank customers, where only about 16% had churned. I compared seven models — Logistic Regression through XGBoost — across three data treatments (original, SMOTE-oversampled, random-undersampled), then RandomizedSearchCV-tuned the top two boosters. The winner was AdaBoost on undersampled data. The most useful piece of the project wasn't the model itself, it was the feature-importance story: customers with low transaction count *and* low revolving balance and only one product with the bank were almost all about to leave — which gave the retention team a simple rule they could act on immediately, even before the model was fully deployed.
