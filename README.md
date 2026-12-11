# ChurnGuard AI – Telecom Customer Retention Intelligence System

## Run locally
Use Python 3.12 and run these from the repository root:

    pip install -r Deployment/requirements.txt
    streamlit run Deployment/app.py

## Notebooks
    pip install -r Deployment/requirements.txt matplotlib seaborn jupyter

Run 01 to 06 in order. On Kaggle, for each notebook: create a notebook, choose File > Import Notebook, add the input `blastchar/telco-customer-churn`, then Run All. In Colab, run them with internet access so the data can download.

## Results
Winner: Logistic Regression (best cross-validated F1, see Reports/Model_Comparison.csv). Final test: Accuracy 0.770, Precision 0.548, Recall 0.757, F1 0.636, ROC_AUC 0.843.

## App behaviour
Risk bands: Low is below the model cut-off in metrics.json (about 32.9%), Medium is from the cut-off to under 60%, High is 60% or more.

Inputs: tenure must be a whole number from 0 to 72, charges cannot be negative, SeniorCitizen must be 0 or 1, and unknown categories are rejected. Blank TotalCharges is accepted only when tenure is 0 and becomes 0. Batch files need all model columns; extra columns are ignored.

Test the app: `python Deployment/test_app.py` (uses Dataset/original_dataset.csv).

## Put on GitHub
1. Sign in at github.com/SabbirEmon2002 and create an empty public repository named Telecom-Churn-Project (do not add a README there).
2. Unzip, open a terminal inside the Telecom-Churn-Project folder (so that Deployment is at the top level of the repository), then:

        git init
        git add .
        git commit -m "Churn project"
        git branch -M main
        git remote add origin https://github.com/SabbirEmon2002/Telecom-Churn-Project.git
        git push -u origin main

If the repository already has your project, commit the changed files to it instead.

## Deploy on Streamlit Community Cloud
1. Sign in at share.streamlit.io with GitHub and choose Create app.
2. Select the repository, branch `main`, and main file path `Deployment/app.py`.
3. In Advanced settings choose Python 3.12. No secrets are needed.
4. Deploy. Streamlit installs `Deployment/requirements.txt`.
5. Test the public link, then add it to this README and your submission.

## Final checklist
- [x] Notebooks run, model saved and reloaded, app tested
- [ ] Pushed to GitHub
- [ ] Deployed and public link tested in a private window

## Business Memo: Reducing Customer Churn
To: Telecom Company Manager. From: Junior Data Scientist.
## Problem and objective
1,869 of 7,043 customers in our sample data (26.5%) left. The aim is to spot likely leavers early so staff can act.
## How it works
The system learned patterns from past customers. Staff enter a customer's details and get a churn probability, a risk level and suggested actions.
## Results on 1,409 unseen customers
It caught 283 of 374 leavers (76%). Of 516 customers flagged, 283 left (55%), so some offers will go to people who would have stayed. Accuracy 77%, ROC-AUC 0.84.
## Three test scenarios (illustrative customers)
A. New, month-to-month, fiber, 95 per month, 2 months: 76% risk. Offer a contract discount, onboarding call and tech support trial.
B. DSL, one-year contract, 65 per month, 24 months: 23% risk. Light follow-up before renewal.
C. DSL with support, two-year contract, 60 months: 1% risk. Loyalty reward only.
## Recommended use
Score customers monthly using the batch upload and contact high-risk ones first. This may reduce losses if offers keep customers; test offers on a small group, compare with a group without offers, and weigh the offer cost against revenue saved. Savings have not been measured yet.

##App link : https://telecom-churn-prediction-lmiqntjmxuyybeeg56yvpc.streamlit.app/
