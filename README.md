# 🔍 ChurnGuard — Customer Churn Prediction System

> **ChurnGuard** is a machine-learning project that analyzes telecom customer data, identifies patterns associated with customer churn, and compares classification models to support customer-retention decisions.

## 📌 Project Overview

Customer churn occurs when customers discontinue a service. Identifying customers who may leave can help a business investigate service or pricing concerns and prioritize retention efforts.

This project covers:
- 🧹 Data cleaning and exploratory data analysis (EDA)
- ⚙️ Numerical and categorical feature preprocessing
- 🤖 Classification model training and comparison
- 📊 Evaluation using classification metrics, confusion matrices, and ROC-AUC
- 🌳 Random Forest feature-importance analysis
- 💡 Business insights and retention recommendations

## 📂 Dataset

- **Dataset:** Telco Customer Churn
- **Source:** [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Original dataset size:** 7,043 rows and 21 columns
- **Target variable:** `Churn`

The `TotalCharges` column is converted to numeric during cleaning. This produces 11 missing values, which are handled by the numerical imputation step in the preprocessing pipeline.

> The dataset is included in the project folder. Check the dataset provider's terms before redistributing it.

## 🧰 Tools and Libraries

- 🐍 Python
- 🐼 Pandas and NumPy
- 📈 Matplotlib and Seaborn
- 🤖 Scikit-learn
- 📓 Jupyter Notebook

## 🗂️ Repository Structure

```text
ChurnGuard/
├── dataset/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── images/
│   ├── confusion_matrix_logistic_regression.png
│   ├── confusion_matrix_random_forest.png
│   ├── feature_importance.png
│   ├── final_model_selection.png
│   └── roc_curve_comparison.png
├── notebooks/
│   └── ChurnGuard_Analysis.ipynb
├── src/
├── .gitignore
├── README.md
└── requirements.txt
```

## 🔄 Project Workflow

1. **Data loading and cleaning:** Inspected the dataset, converted `TotalCharges` to numeric, and identified missing values.
2. **Exploratory data analysis:** Examined churn distribution and churn patterns across contract type, internet service, tenure, and monthly charges.
3. **Preprocessing:** Used a `ColumnTransformer` with median imputation and `StandardScaler` for numerical features, and most-frequent imputation and `OneHotEncoder` for categorical features.
4. **Train-test split:** Prepared training and testing data using stratification.
5. **Model training:** Trained Logistic Regression and Random Forest classifiers using preprocessing pipelines.
6. **Evaluation:** Compared accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices.
7. **Feature importance:** Examined the Random Forest model's feature importances.
8. **Model selection:** Selected Logistic Regression for the stated retention-focused objective.

## 🔎 Key Exploratory Findings

The analysis in the notebook found:

- 📄 Month-to-month customers had the highest churn rate (**42.71%**); two-year contract customers had the lowest (**2.85%**).
- 🌐 Fiber optic customers had a higher churn rate (**41.89%**) than DSL customers (**19.00%**).
- ⏳ Customers who churned had a lower average tenure (**17.98 months**) than customers who stayed (**37.65 months**).
- 💳 Customers who churned had higher average monthly charges (**$74.44**) than customers who stayed (**$61.31**).
- 📊 The notebook's churn distribution was **26.58% churn** and **73.42% non-churn**.

## 📈 Model Performance

The following results are from the model comparison in the notebook:

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 73.81% | **76.58%** |
| Precision | 50.43% | **55.21%** |
| Recall | **78.34%** | 62.30% |
| F1-score | **61.36%** | 58.54% |
| ROC-AUC | **0.8413** | 0.8218 |

### 🧮 Confusion Matrix — Logistic Regression

![Logistic Regression confusion matrix](images/confusion_matrix_logistic_regression.png)

### 🌲 Confusion Matrix — Random Forest

![Random Forest confusion matrix](images/confusion_matrix_random_forest.png)

### 📉 ROC Curve Comparison

![ROC curve comparison](images/roc_curve_comparison.png)

## ⭐ Feature Importance

The Random Forest feature-importance analysis ranked `TotalCharges`, `tenure`, and `MonthlyCharges` among the leading features, followed by contract type and service-related features.

![Random Forest feature importance](images/feature_importance.png)

Feature importance describes how the trained model used features for prediction; it does not establish that a feature causes churn.

## 🏆 Final Model Selection

**Logistic Regression** was selected as the preferred model for this project's retention-focused objective.

Random Forest achieved higher accuracy (**76.58%**) and precision (**55.21%**). Logistic Regression achieved higher recall (**78.34%**), F1-score (**61.36%**), and ROC-AUC (**0.8413**). Its higher recall means it identified a larger proportion of actual churners in the test set, which is useful when the business wants to avoid missing customers who may leave.

The choice depends on the relative business costs of false positives and false negatives; the selected model is not universally best for every use case.

![Final model selection](images/final_model_selection.png)

## 💼 Business Recommendations

Based on the exploratory findings:
- 🎯 Consider targeted retention offers for month-to-month customers.
- 🌐 Investigate service experience and expectations among fiber optic customers.
- 🌱 Develop onboarding and engagement initiatives for newer customers.
- 💰 Review pricing concerns among customers with higher monthly charges.
- 📬 Use model predictions to prioritize customers for retention outreach, while validating the cost and effectiveness of each intervention.

## ▶️ How to Run

1. Clone the repository:

   ```bash
   git clone https://github.com/heersagaria09/ChurnGuard.git
   ```

2. Move into the project directory:

   ```bash
   cd ChurnGuard
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Launch Jupyter:

   ```bash
   jupyter notebook
   ```

5. Open `notebooks/ChurnGuard_Analysis.ipynb` and run the notebook cells.

### Run the interactive app

Install the requirements and launch the Streamlit app from the repository root:

```bash
pip install -r requirements.txt
streamlit run app.py
```

To publish it with [Streamlit Community Cloud](https://share.streamlit.io/), create a
new app from this repository's `main` branch and set the main file path to `app.py`.
The app trains the selected Logistic Regression pipeline from the included dataset
when it starts.

## 🎓 Key Learnings

- Cleaning and exploring real-world tabular data
- Building preprocessing pipelines for numerical and categorical features
- Training classification models with Scikit-learn
- Evaluating models beyond accuracy
- Interpreting confusion matrices and ROC-AUC
- Comparing model performance against a business objective
- Communicating analytical findings and recommendations

---

## 👨‍💻 Developer

**Heer Sagaria**

B.Tech Computer Science & Engineering

Machine Learning & Data Analytics Enthusiast

---

**Project Category:** Data Analytics | Machine Learning | Python | Scikit-learn
