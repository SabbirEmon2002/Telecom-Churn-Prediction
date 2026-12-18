# ChurnGuard – Telecom Customer Retention Intelligence System

An end-to-end machine learning project that predicts customer churn, identifies customers at risk of leaving, and provides retention recommendations through an interactive Streamlit application.

**Live application:** https://telecom-churn-prediction-lmiqntjmxuyybeeg56yvpc.streamlit.app/


## 1. Project Overview

Customer churn occurs when customers stop using a company's services. This project uses machine learning to identify customers who may leave a telecom provider so that the company can prioritize retention efforts.

The project includes:
- Data cleaning and exploratory data analysis.
- Feature engineering and preprocessing.
- Four classification algorithms: Logistic Regression, Decision Tree, Random Forest, and K-Nearest Neighbors (KNN).
- Model comparison, tuning, and evaluation.
- A Streamlit application for individual and batch customer predictions.
- A business memo with recommendations.

## 2. Dataset

The project uses the IBM Telco Customer Churn dataset.

- Total records: 7,043 customers.
- Churned customers: 1,869 (26.54%).
- Customers who stayed: 5,174 (73.46%).
- Target variable: `Churn`.

The dataset includes customer demographics, subscribed services, contract information, payment methods, tenure, and billing details.

## 3. Machine Learning Workflow

The six notebooks are organized in the following order:

| Notebook | Purpose |
|---|---|
| `01_Data_Cleaning.ipynb` | Data inspection and cleaning |
| `02_Exploratory_Data_Analysis.ipynb` | Exploratory data analysis and visualization |
| `03_Feature_Engineering.ipynb` | Feature preparation and preprocessing |
| `04_Baseline_Model.ipynb` | Baseline model development |
| `05_Model_Comparison.ipynb` | Comparison of classification algorithms |
| `06_Model_Tuning_Evaluation.ipynb` | Model tuning and final evaluation |

The final selected model is Logistic Regression.

## 4. Final Model Performance

The final evaluation used a stratified train-test split:

- Training records: 5,634
- Testing records: 1,409
- Random state: 507
- Classification threshold: 0.3294

| Metric | Final result |
|---|---:|
| Accuracy | 77.00% |
| Precision | 54.84% |
| Recall | 75.67% |
| F1-score | 63.60% |
| ROC-AUC | 0.8428 |

The model prioritizes identifying customers who may churn. Its recall indicates that it identifies approximately 75.67% of actual churn cases in the test set.

## 5. Streamlit Application

The application, **ChurnGuard AI**, provides an interactive interface for customer churn screening.

Main capabilities:
- Individual customer risk prediction.
- Churn probability and risk classification.
- Retention recommendations.
- Batch prediction using CSV uploads.
- Input validation and error handling.

### Risk Classification

| Risk level | Probability |
|---|---|
| Low risk | Below 32.94% |
| Medium risk | 32.94% to below 60% |
| High risk | 60% or above |

The binary churn prediction uses the model's 32.94% classification threshold.

**Open the live application:**  
https://telecom-churn-prediction-lmiqntjmxuyybeeg56yvpc.streamlit.app/

## 6. Repository Structure

```text
Telecom-Churn-Prediction/
│
├── 01_Data_Cleaning.ipynb
├── 02_Exploratory_Data_Analysis.ipynb
├── 03_Feature_Engineering.ipynb
├── 04_Baseline_Model.ipynb
├── 05_Model_Comparison.ipynb
├── 06_Model_Tuning_Evaluation.ipynb
│
├── app.py
├── test_app.py
├── requirements.txt
│
├── model.pkl
├── baseline_model.pkl
├── Logistic_Regression.pkl
├── Decision_Tree.pkl
├── Random_Forest.pkl
├── KNN.pkl
│
├── metrics.json
├── Model_Comparison.csv
├── original_dataset.csv
├── cleaned_dataset.csv
├── train.csv
├── test.csv
│
├── Business_Memo.pdf
├── LICENSE
└── README.md
```

## 7. Run the Project Locally

### Requirements

- Python 3.12
- pip
- Git

### Step 1: Clone the repository

```bash
git clone https://github.com/SabbirEmon2002/Telecom-Churn-Prediction.git
cd Telecom-Churn-Prediction
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Run the Streamlit application

```bash
streamlit run app.py
```

The application should open in your browser.

### Step 4: Run application tests

```bash
python test_app.py
```

The test suite checks individual predictions, risk thresholds, batch CSV processing, input validation, and consistency between the saved model and evaluation metrics.

## 8. Business Recommendations

The model can help a telecom retention team prioritize customers who are more likely to leave.

Suggested actions include:
- Contact high-risk customers first.
- Review contract type, tenure, payment method, and service subscriptions.
- Offer relevant discounts or service support where appropriate.
- Evaluate retention campaigns using controlled comparisons.

The model's predictions should support business decisions, not replace human judgment. Actual financial savings have not been measured in this project.

## 9. Limitations

- The model was trained and evaluated on a historical dataset.
- Performance may differ for other telecom providers or customer populations.
- False positive predictions may cause the company to contact customers who would have stayed.
- Predictive associations do not prove that a particular customer characteristic causes churn.
- Real-world deployment would require ongoing monitoring and periodic model evaluation.

