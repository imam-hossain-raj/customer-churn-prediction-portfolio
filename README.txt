Customer Churn Prediction Artefact
7CS077 Dissertation

Student: Imam Hossain Ali Raj
University of Wolverhampton

OVERVIEW

This artefact supports the dissertation “Design and Evaluation of an Explainable Machine Learning Framework for Customer Churn Prediction in the Telecommunications Sector”.

The Streamlit dashboard uses a saved XGBoost-SMOTENC pipeline to predict customer churn and display individual SHAP explanations. It also presents the recorded test-set results for six model variants.

FILES

- app.py: Streamlit application.
- churn_xgboost_smotenc_model.joblib: Inference-only fitted model and supporting metadata; the fitted SMOTENC sampler is removed.
- Jupyter notebook and HTML export: Analysis code; stored outputs have been cleared in this portfolio edition.
- README.txt: Setup and usage instructions.

INSTALLATION

Keep app.py and churn_xgboost_smotenc_model.joblib in the same folder.

The development environment used Python 3.13.5. The package versions below were recorded from that environment.

Open Anaconda Prompt or a terminal, activate your Python environment, and navigate to the folder containing the application.

Install the dependencies by running the following command as one line:

python -m pip install streamlit==1.45.1 pandas==2.3.3 numpy==2.1.3 joblib==1.5.3 shap==0.52.0 matplotlib==3.10.8 scikit-learn==1.6.1 imbalanced-learn==0.13.0 xgboost==3.4.1 scipy==1.17.1 jupyter==1.1.1 ipykernel==6.29.5


RUNNING THE APPLICATION

From the folder containing app.py and churn_xgboost_smotenc_model.joblib, run:

streamlit run app.py

Open the local address displayed in the terminal.

The dashboard loads the saved model. Retraining is not required.

USING THE DASHBOARD

1. Enter the customer’s demographic, service, contract and billing information.
2. Select Predict Churn.
3. Review the predicted class, model-estimated churn probability, risk band and SHAP explanation.
4. Open the Model Comparison tab to view the recorded results for the six model variants.

TotalCharges is calculated automatically as tenure multiplied by MonthlyCharges. Dependent service fields update to prevent invalid combinations.

The classification threshold is 50%. Risk bands are Low below 30%, Medium from 30% to below 70%, and High at 70% or above. These display bands do not change the classification threshold.

The Model Comparison tab displays fixed experimental results and does not retrain the models.

NOTEBOOK

Open the .ipynb file in Jupyter Notebook or JupyterLab to inspect the executable analysis. Rerunning the analysis requires the dataset and appropriate dependencies. Adjust the dataset path if necessary.

Open the output-free HTML export in a web browser to inspect the recorded analysis code and explanation without executing the notebook.

DATASET

The study used the IBM Telco Customer Churn dataset:

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The dataset is required to rerun the analysis. It is not required to run the dashboard using the saved model.

LIMITATIONS

This is an academic prototype evaluated using one public dataset. Predictions have not been validated for operational business decisions.

SHAP explains model predictions and does not establish causation.

The dashboard estimates TotalCharges from tenure and current MonthlyCharges. This may differ from actual cumulative billing history.

PORTFOLIO EXPORT

The model was verified against the original with 256 synthetic profiles and eight SHAP comparisons. The dashboard was smoke-tested with the inference-only model. Install the tested requirements from requirements.txt. The original academic submission and private repositories are unchanged.
