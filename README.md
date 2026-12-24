# Bank Customer Churn Prediction

## 1. Business Problem

The goal of this project is to predict customer churn in a bank using a dataset of 10,000 customers, where around 20.4% of them have left the bank. More importantly, we want to **prioritize customers who are at risk of leaving** so the bank can use its limited retention budget more effectively. Instead of using only a simple 0 or 1 output, we used churn probabilities to rank customers, allowing the bank's team to focus on those with the highest churn risk and the largest **Balance at Risk**.

## 2. Dataset & Key Data Findings

- The dataset contains 10,000 records and 18 columns about bank customers. There are no missing values or duplicate rows.
- **Target Leakage:** During our initial analysis, we found that 99.5% of customers with `Complain = 1` had left the bank (2,034 out of 2,044 customers). Since complaints seem to be recorded at the time of churn or shortly before the customer leaves, this column is not a useful early warning signal. Because of that, we removed it along with the identifier columns (`RowNumber`, `CustomerId`, and `Surname`).
- Before starting EDA, we split the data into 80% training data (8,000 rows) and 20% test data (2,000 rows) using **Stratified Sampling**, so the test data would remain untouched until the final evaluation.
- During EDA, we found that middle-aged customers (40–60), customers from Germany, inactive customers, customers with 3 or 4 products, and especially customers with higher account balances had higher churn rates. This means the bank is losing customers with valuable deposits.

## 3. Modeling & Threshold Selection

Because our dataset is imbalanced, with a churn rate of 20.4%, we used **PR-AUC** as our main evaluation metric and **ROC-AUC** as a secondary metric instead of relying on Accuracy. We compared the models on the Validation set, and **CatBoost** achieved the highest scores in both metrics. It was selected as our final model without showing severe overfitting. After that, we selected a decision threshold of **`0.3`** using the same Validation set, achieving 58.5% Precision and identifying 64.5% of the deposits at risk. This way, we did not use any information from the test set when selecting the threshold.

| Model | Train PR-AUC | Val PR-AUC | Val ROC-AUC |
| :--- | :---: | :---: | :---: |
| Logistic Regression | 0.4654 | 0.4587 | 0.7662 |
| Random Forest | 1.0000 | 0.6630 | 0.8455 |
| XGBoost | 0.7554 | 0.6925 | 0.8578 |
| Gradient Boosting | 0.7619 | 0.6973 | 0.8598 |
| **CatBoost (Selected)** | **0.7789** | **0.7077** | **0.8651** |

## 4. Final Test Results & Business Recommendation

- We trained the CatBoost model on the full 8,000 training rows and evaluated it on the test set for the first time. The model achieved a **PR-AUC of `0.7389`** and an **ROC-AUC of `0.8829`**.
- The most important features were the number of products, age, account balance, country, and customer activity. These results matched well with what we found during EDA.
- During the final evaluation, the default threshold of `0.5` could identify only 51% of the deposits at risk. However, using our selected threshold of **`0.3`**, we targeted 451 customers (around 22.5% of the test set) with a Precision of `62.3%`, and identified **`68.8%` of the total deposits at risk**.
- **Business Recommendation:** Use the `0.3` threshold to create the main list of customers at risk, but choose the type of follow-up based on their account balance: direct contact and special offers for customers with higher balances, and low-cost messages or emails for customers with lower balances.

## 5. Tools & Dataset

- **Libraries:** `Python`, `pandas`, `NumPy`, `scikit-learn`, `CatBoost`, `XGBoost`, `Matplotlib`, and `Seaborn`.
- The project was developed and run in **Google Colab**. The dataset file is `Customer-Churn-Records.csv`, available on Kaggle: [Bank Customer Churn Dataset](https://www.kaggle.com/datasets/radheshyamkollipara/bank-customer-churn).
