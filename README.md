# Explainable Customer Churn Prediction

## Project Overview

This project was developed as part of my MSc dissertation, focusing on explainable machine learning for customer churn prediction in the telecommunications sector.

The project combines predictive modelling, class imbalance handling, explainable AI (XAI), and an interactive Streamlit dashboard to identify customers at risk of churn and explain individual predictions.

## Project Objectives

- Analyse customer churn patterns in telecommunications.
- Develop and compare machine learning classification models.
- Investigate the impact of class imbalance using SMOTENC.
- Explain model predictions using SHAP.
- Develop an interactive customer churn prediction dashboard.

## Dataset

The project uses the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), which contains customer demographics, service subscriptions, contract information, billing details, and churn status.

The original dataset is not redistributed with this portfolio. To rerun the notebook, obtain the dataset from its source and place WA_Fn-UseC_-Telco-Customer-Churn.csv alongside the notebook. The application runs without the dataset using the inference-only model.

## Technologies and Tools

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Class Imbalance | SMOTENC, Imbalanced-learn |
| Explainable AI | SHAP |
| Visualisation | Matplotlib |
| Dashboard | Streamlit |
| Development | Jupyter Notebook, VS Code |
| Model Serialisation | Joblib |

## Machine Learning Models

Six model variants were developed and evaluated:

- Logistic Regression
- Logistic Regression with SMOTENC
- Random Forest
- Random Forest with SMOTENC
- XGBoost
- XGBoost with SMOTENC

## Model Performance

Independent test-set evaluation results:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 80.45% | 64.95% | 57.49% | 0.6099 | 0.8359 |
| Logistic Regression + SMOTENC | 73.06% | 49.56% | 75.13% | 0.5972 | 0.8280 |
| Random Forest | 79.46% | 64.03% | 51.87% | 0.5731 | 0.8321 |
| Random Forest + SMOTENC | 76.26% | 54.20% | 68.98% | 0.6071 | 0.8243 |
| XGBoost | 79.39% | 63.82% | 51.87% | 0.5723 | 0.8403 |
| XGBoost + SMOTENC | 75.12% | 52.21% | 75.67% | 0.6179 | 0.8324 |

### Final Model Selection

XGBoost with SMOTENC was selected based on its highest mean cross-validation F1-score of 0.6364.

On the independent test set, the selected model achieved:

- **Accuracy:** 75.12%
- **Recall:** 75.67%
- **F1-score:** 0.6179
- **ROC-AUC:** 0.8324
- **PR-AUC:** 0.6319

The selected model provides a balance between identifying potential churners and overall classification performance.

## Explainable AI (XAI)

SHAP is used to explain individual model predictions and improve model transparency.

The explanations help users understand which customer characteristics contribute towards churn or customer retention.

SHAP contributions explain model behaviour rather than causal relationships.

## Interactive Streamlit Dashboard

The dashboard provides:

- Customer information input
- Customer churn prediction
- Predicted churn probability
- Low, medium and high risk categories
- Individual SHAP explanations
- SHAP waterfall visualisations
- Interactive model performance comparison

## Repository Contents

| File Type | Description |
|---|---|
| customer_churn_analysis.ipynb | Reproducible analysis and model development; saved outputs cleared |
| customer_churn_analysis.html | Output-free HTML export of the notebook |
| app.py | Interactive Streamlit dashboard |
| churn_xgboost_smotenc_model.joblib | Inference-only fitted model; training sampler discarded |
| README.txt | Original project documentation |
| README.md | Project overview |
| requirements.txt | Tested Python package versions |

## Running the Application Locally

Tested using Python 3.13.5. Download or clone the project files and open a terminal in their directory. Create and activate an isolated Python environment if possible.

Install the pinned dependencies:

~~~bash
python -m pip install -r requirements.txt
~~~

Launch the dashboard:

~~~bash
python -m streamlit run app.py
~~~

Open the local URL displayed by Streamlit. Keep the trusted Joblib model file next to app.py. The saved inference-only model was checked against the original fitted pipeline on 256 synthetic profiles; prediction probabilities matched exactly. SHAP values matched for eight synthetic profiles.

The notebook source is provided for reproducibility, with all saved execution outputs removed. Rerunning it requires the source dataset and the pinned packages; the HTML is an output-free code and explanation export. The performance figures are recorded dissertation results, not a newly trained evaluation.

## Skills Demonstrated

- Exploratory Data Analysis
- Data Preprocessing
- Feature Engineering
- Machine Learning Classification
- Class Imbalance Handling
- Model Evaluation
- Explainable Artificial Intelligence
- Interactive Dashboard Development
- Python Programming

## Limitations

This project is an academic prototype. Predictions represent model estimates and should not be interpreted as causal explanations or production-ready business decisions.

The portfolio export excludes SMOTENC fitted neighbour samples; the trained classifier and fitted preprocessing are preserved. This removes retained sample rows but does not constitute formal anonymisation of a trained model. Review university and dataset redistribution terms before publication.

## Author

**Imam Hossain Ali Raj**

MSc Dissertation Project

[GitHub Profile](https://github.com/imam-hossain-raj)
