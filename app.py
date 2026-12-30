# ----------------------------------
# Customer Churn Prediction Dashboard
# ----------------------------------

# This Streamlit app uses the final machine-learning model
# developed for the dissertation.
#
# The dashboard allows the user to:
# 1. Enter information about one telecom customer.
# 2. Generate a churn prediction and probability.
# 3. View a local SHAP explanation for that prediction.
# 4. Compare the performance of all six model variants.
# ---------------------------------------------------------


# Import the Python libraries used by the dashboard.
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt


# --------------
# PAGE SETTINGS
# --------------

# Configure the browser tab and use a wide page layout.
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ----------------
# PAGE STYLE
# ----------------

# Custom CSS is used only to improve the appearance of
# the Streamlit dashboard. It does not affect the model.
st.markdown(
    """
    <style>

        /* Main page background */
        html,
        body,
        [data-testid="stAppViewContainer"],
        .stApp {
            background: linear-gradient(
                135deg,
                #eef4fb 0%,
                #f8fbff 55%,
                #eef7f4 100%
            ) !important;
        }


        /* Streamlit top bar */
        header[data-testid="stHeader"] {
            background-color: #17324d !important;
        }


        /* Keep the toolbar background transparent */
        [data-testid="stToolbar"] {
            background: transparent !important;
        }


        /* Set the main page width and spacing */
        .block-container {
            max-width: 1250px;
            padding-top: 2rem;
            padding-bottom: 3rem;
            padding-left: 5rem;
            padding-right: 2rem;
        }


        /* Heading colours */
        h1,
        h2,
        h3 {
            color: #123a63 !important;
        }


        /* Normal paragraph text */
        [data-testid="stMarkdownContainer"] p {
            color: #23415f !important;
            -webkit-text-fill-color: #23415f !important;
        }


        /* Labels above input fields */
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p {
            color: #23415f !important;
            -webkit-text-fill-color: #23415f !important;
        }


        /* Customer input card */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #ffffff !important;
            border-color: #c9d9e8 !important;
            border-radius: 16px !important;
            box-shadow: 0 8px 24px rgba(30, 73, 118, 0.08);
        }


        /* Dropdown boxes */
        div[data-baseweb="select"] > div {
            background-color: #ffffff !important;
            color: #17324d !important;
            border-color: #bfd1e2 !important;
        }


        /* Dropdown text */
        div[data-baseweb="select"] span {
            color: #17324d !important;
            -webkit-text-fill-color: #17324d !important;
        }


        /* Number input boxes */
        [data-testid="stNumberInput"] input {
            background-color: #ffffff !important;
            color: #17324d !important;
            -webkit-text-fill-color: #17324d !important;
        }


        /* Number input plus and minus buttons */
        [data-testid="stNumberInput"] button {
            background-color: #e7f0f8 !important;
            color: #17324d !important;
            border-color: #bfd1e2 !important;
        }


        [data-testid="stNumberInput"] button svg {
            color: #17324d !important;
            fill: #17324d !important;
        }


        [data-testid="stNumberInput"] button:hover {
            background-color: #d6e6f3 !important;
        }


        /* Predict Churn button */
        div[data-testid="stButton"] button {
            width: 100% !important;
            min-height: 3.2rem !important;
            background-color: #2f6fa5 !important;
            border: none !important;
            border-radius: 10px !important;
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            font-weight: 600 !important;
        }


        /* Keep button text white */
        div[data-testid="stButton"] button * {
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
        }


        /* Button hover colour */
        div[data-testid="stButton"] button:hover {
            background-color: #255a86 !important;
        }


        /* Expander text */
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary *,
        [data-testid="stExpander"] p,
        [data-testid="stExpander"] span {
            color: #17324d !important;
            -webkit-text-fill-color: #17324d !important;
        }


        /* Rounded tables */
        [data-testid="stDataFrame"] {
            border-radius: 12px;
            overflow: hidden;
        }


        /* Softer caption colour */
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {
            color: #637b91 !important;
            -webkit-text-fill-color: #637b91 !important;
        }


        /* Tablet layout */
        @media (max-width: 900px) {

            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
                padding-top: 1.5rem;
            }

            h1 {
                font-size: 2rem !important;
            }
        }


        /* Small-screen layout */
        @media (max-width: 600px) {

            .block-container {
                padding-left: 0.75rem;
                padding-right: 0.75rem;
            }

            h1 {
                font-size: 1.7rem !important;
            }

            [data-testid="stVerticalBlockBorderWrapper"] {
                padding: 0.2rem !important;
            }
        }

    </style>
    """,
    unsafe_allow_html=True
)


# ----------------------
# LOAD THE TRAINED MODEL
# ----------------------

# This is the saved model bundle created during
# machine-learning development.
MODEL_FILE = "churn_xgboost_smotenc_model.joblib"


# Streamlit reruns this Python file whenever the user
# changes an input.
#
# Caching avoids loading the model from disk again
# on every rerun.
@st.cache_resource
def load_model():

    return joblib.load(
        MODEL_FILE
    )


# Try to load the saved model.
try:

    model_bundle = load_model()

except Exception as error:

    st.error(
        "The saved model could not be loaded. "
        "Check that 'churn_xgboost_smotenc_model.joblib' "
        "is in the same folder as app.py."
    )

    st.exception(
        error
    )

    st.stop()


# -------------------------------
# GET THE SAVED MODEL COMPONENTS
# -------------------------------

# Complete fitted prediction pipeline.
pipeline = model_bundle[
    "pipeline"
]

# Exact order of the 19 original model inputs.
feature_order = model_bundle[
    "feature_order"
]

# Valid categorical options saved during model development.
category_options = model_bundle[
    "category_options"
]

# Names of the transformed features used by SHAP.
shap_feature_names = model_bundle[
    "shap_feature_names"
]

# Get the fitted preprocessing stage that appears
# before SMOTENC in the training pipeline.
fitted_pre_smote = pipeline.named_steps[
    "pre_smote"
]

# Get the fitted preprocessing stage that appears
# after SMOTENC.
fitted_post_smote = pipeline.named_steps[
    "post_smote"
]

# Get the final fitted XGBoost model.
fitted_xgboost = pipeline.named_steps[
    "model"
]

# Create the SHAP TreeExplainer once.
shap_explainer = shap.TreeExplainer(
    fitted_xgboost
)


# ------------------------
# DASHBOARD INTRODUCTION
# ------------------------

st.title(
    "Customer Churn Prediction Dashboard"
)


st.caption(
    "Explainable Machine Learning Framework for the Telecommunications Sector"
)


st.write(
    """
    This dashboard uses the final machine-learning model developed in this study
    to estimate whether a telecom customer is likely to churn.

    Enter the customer's information below and select **Predict Churn**
    to generate a prediction and an explanation.
    """
)


# -------------------------
# CREATE THE TWO MAIN TABS
# -------------------------

prediction_tab, comparison_tab = st.tabs(
    [
        "Customer Prediction",
        "Model Comparison"
    ]
)


# =========================
# CUSTOMER PREDICTION TAB
# =========================

with prediction_tab:

    # ---------------------
    # CUSTOMER INFORMATION
    # ---------------------
    st.subheader(
        "Customer Information"
    )


    with st.container(
        border=True
    ):

        col1, col2, col3 = st.columns(
            3,
            gap="large"
        )

        # -----------------------------
        # COLUMN 1: CUSTOMER DETAILS
        # -----------------------------

        with col1:

            gender = st.selectbox(
                "Gender",
                category_options[
                    "gender"
                ]
            )


            senior_citizen = st.selectbox(
                "Senior Citizen",
                category_options[
                    "SeniorCitizen"
                ],
                format_func=lambda x: (
                    "Yes"
                    if x == 1
                    else "No"
                )
            )


            partner = st.selectbox(
                "Partner",
                category_options[
                    "Partner"
                ]
            )


            dependents = st.selectbox(
                "Dependents",
                category_options[
                    "Dependents"
                ]
            )


            tenure = st.number_input(
                "Tenure (months)",
                min_value=0,
                max_value=100,
                value=12,
                step=1
            )


            phone_service = st.selectbox(
                "Phone Service",
                category_options[
                    "PhoneService"
                ]
            )


        # ----------------------------
        # COLUMN 2: CUSTOMER SERVICES
        # ----------------------------

        with col2:

            # ---------------------------------
            # PHONE SERVICE INPUT VALIDATION
            # ---------------------------------

            if phone_service == "No":

                multiple_lines_options = [
                    "No phone service"
                ]

                lock_multiple_lines = True

            else:

                multiple_lines_options = [
                    option
                    for option in category_options[
                        "MultipleLines"
                    ]
                    if option != "No phone service"
                ]

                lock_multiple_lines = False


            multiple_lines = st.selectbox(
                "Multiple Lines",
                multiple_lines_options,
                disabled=lock_multiple_lines,
                help=(
                    "This field is set automatically when "
                    "Phone Service is No."
                    if lock_multiple_lines
                    else None
                )
            )


            internet_service = st.selectbox(
                "Internet Service",
                category_options[
                    "InternetService"
                ]
            )


            # ------------------------------------
            # INTERNET SERVICE INPUT VALIDATION
            # ------------------------------------

            if internet_service == "No":

                lock_internet_fields = True


                online_security_options = [
                    "No internet service"
                ]


                online_backup_options = [
                    "No internet service"
                ]


                device_protection_options = [
                    "No internet service"
                ]


                tech_support_options = [
                    "No internet service"
                ]


                streaming_tv_options = [
                    "No internet service"
                ]


                streaming_movies_options = [
                    "No internet service"
                ]


            else:

                lock_internet_fields = False


                online_security_options = [
                    option
                    for option in category_options[
                        "OnlineSecurity"
                    ]
                    if option != "No internet service"
                ]


                online_backup_options = [
                    option
                    for option in category_options[
                        "OnlineBackup"
                    ]
                    if option != "No internet service"
                ]


                device_protection_options = [
                    option
                    for option in category_options[
                        "DeviceProtection"
                    ]
                    if option != "No internet service"
                ]


                tech_support_options = [
                    option
                    for option in category_options[
                        "TechSupport"
                    ]
                    if option != "No internet service"
                ]


                streaming_tv_options = [
                    option
                    for option in category_options[
                        "StreamingTV"
                    ]
                    if option != "No internet service"
                ]


                streaming_movies_options = [
                    option
                    for option in category_options[
                        "StreamingMovies"
                    ]
                    if option != "No internet service"
                ]


            online_security = st.selectbox(
                "Online Security",
                online_security_options,
                disabled=lock_internet_fields
            )


            online_backup = st.selectbox(
                "Online Backup",
                online_backup_options,
                disabled=lock_internet_fields
            )


            device_protection = st.selectbox(
                "Device Protection",
                device_protection_options,
                disabled=lock_internet_fields
            )


            tech_support = st.selectbox(
                "Tech Support",
                tech_support_options,
                disabled=lock_internet_fields
            )


            streaming_tv = st.selectbox(
                "Streaming TV",
                streaming_tv_options,
                disabled=lock_internet_fields
            )


            streaming_movies = st.selectbox(
                "Streaming Movies",
                streaming_movies_options,
                disabled=lock_internet_fields
            )


        # --------------------------------
        # COLUMN 3: CONTRACT AND BILLING
        # --------------------------------
        with col3:

            contract = st.selectbox(
                "Contract",
                category_options[
                    "Contract"
                ]
            )


            paperless_billing = st.selectbox(
                "Paperless Billing",
                category_options[
                    "PaperlessBilling"
                ]
            )


            payment_method = st.selectbox(
                "Payment Method",
                category_options[
                    "PaymentMethod"
                ]
            )


            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0,
                step=0.5
            )

            # ----------------------------------
            # AUTOMATIC TOTAL CHARGES
            # ----------------------------------
            total_charges = float(
                tenure * monthly_charges
            )


            st.number_input(
                "Total Charges",
                min_value=0.0,
                value=total_charges,
                step=1.0,
                disabled=True,
                help=(
                    "Calculated automatically as "
                    "Tenure × Monthly Charges."
                )
            )


        submitted = st.button(
            "Predict Churn",
            use_container_width=True
        )


    # -------------------
    # MAKE THE PREDICTION
    # -------------------

    if submitted:

        # Collect the values entered in the dashboard into
        # one customer record using the original training feature names.
        customer_data = {

            "gender":
                gender,

            "SeniorCitizen":
                senior_citizen,

            "Partner":
                partner,

            "Dependents":
                dependents,

            "tenure":
                tenure,

            "PhoneService":
                phone_service,

            "MultipleLines":
                multiple_lines,

            "InternetService":
                internet_service,

            "OnlineSecurity":
                online_security,

            "OnlineBackup":
                online_backup,

            "DeviceProtection":
                device_protection,

            "TechSupport":
                tech_support,

            "StreamingTV":
                streaming_tv,

            "StreamingMovies":
                streaming_movies,

            "Contract":
                contract,

            "PaperlessBilling":
                paperless_billing,

            "PaymentMethod":
                payment_method,

            "MonthlyCharges":
                monthly_charges,

            "TotalCharges":
                total_charges
        }


        customer_df = pd.DataFrame(
            [
                customer_data
            ]
        )


        customer_df = customer_df[
            feature_order
        ]


        # --------------------------------
        # CALCULATE CHURN PROBABILITY
        # --------------------------------

        churn_probability = (
            pipeline.predict_proba(
                customer_df
            )[0, 1]
        )


        # -------------------
        # DECISION THRESHOLD
        # -------------------

        decision_threshold = 0.50


        prediction = int(
            churn_probability >= decision_threshold
        )


        # -----------------
        # CHURN RISK BAND
        # -----------------

        if churn_probability < 0.30:

            risk_band = "Low"

        elif churn_probability < 0.70:

            risk_band = "Medium"

        else:

            risk_band = "High"


        # --------------------------
        # SHOW THE PREDICTION RESULT
        # --------------------------

        st.subheader(
            "Prediction Result"
        )


        if prediction == 1:

            st.markdown(
                """
                <div style="
                background-color:#f8d7da;
                color:#721c24;
                border:1px solid #f1aeb5;
                border-radius:10px;
                padding:16px;
                font-weight:600;
                margin-bottom:16px;
                ">
                Prediction: Customer is likely to churn.
                </div>
                """,
                unsafe_allow_html=True
            )


        else:

            st.markdown(
                """
                <div style="
                background-color:#d1f2df;
                color:#155724;
                border:1px solid #a9dfbf;
                border-radius:10px;
                padding:16px;
                font-weight:600;
                margin-bottom:16px;
                ">
                Prediction: Customer is likely to remain.
                </div>
                """,
                unsafe_allow_html=True
            )


        # ------------------------------------
        # PROBABILITY, RISK BAND AND THRESHOLD
        # ------------------------------------

        st.markdown(
            f"""
            <div style="
            background-color:#ffffff;
            border:1px solid #c9d9e8;
            border-radius:14px;
            padding:18px;
            margin-bottom:10px;
            box-shadow:0 4px 12px rgba(30,73,118,0.04);
            ">

            <div style="
            color:#5f7183;
            font-size:0.95rem;
            font-weight:500;
            margin-bottom:6px;
            ">
            Predicted Churn Probability
            </div>

            <div style="
            color:#17324d;
            font-size:2rem;
            font-weight:700;
            margin-bottom:12px;
            ">
            {churn_probability * 100:.2f}%
            </div>

            <div style="
            color:#23415f;
            font-size:0.95rem;
            line-height:1.8;
            ">
            <strong>Risk Band:</strong> {risk_band}<br>
            <strong>Decision Threshold:</strong>
            {decision_threshold * 100:.0f}%
            </div>

            </div>
            """,
            unsafe_allow_html=True
        )


        st.caption(
            "The 50% threshold is used to classify customers as churn or remain. "
            "The Low, Medium and High risk bands are provided only to make the "
            "predicted probability easier to interpret."
        )


        with st.expander(
            "View Customer Input"
        ):

            st.dataframe(
                customer_df.T,
                use_container_width=True
            )


        # -----------------
        # SHAP EXPLANATION
        # -----------------

        st.subheader(
            "Why did the model make this prediction?"
        )


        st.write(
            """
            SHAP shows which customer characteristics pushed the model
            towards churn or towards remaining.

            These values explain the model's behaviour and should not
            be interpreted as causal effects.
            """
        )


        # -------------------------------
        # PREPARE THIS CUSTOMER FOR SHAP
        # -------------------------------

        customer_pre_shap = (
            fitted_pre_smote.transform(
                customer_df
            )
        )


        customer_shap_array = (
            fitted_post_smote.transform(
                customer_pre_shap
            )
        )


        customer_shap_df = pd.DataFrame(
            customer_shap_array,
            columns=shap_feature_names
        )


        customer_shap_values = (
            shap_explainer(
                customer_shap_df
            )
        )


        # --------------------------
        # BUILD LOCAL SHAP RESULTS
        # --------------------------

        local_explanation = pd.DataFrame(
            {
                "Feature":
                    shap_feature_names,

                "Value":
                    customer_shap_df.iloc[
                        0
                    ].values,

                "SHAP Contribution":
                    customer_shap_values.values[
                        0
                    ]
            }
        )


        # ----------------------------
        # USER-FRIENDLY FEATURE NAMES
        # ----------------------------

        readable_feature_names = {

            "gender":
                "Gender",

            "SeniorCitizen":
                "Senior Citizen",

            "Partner":
                "Partner",

            "Dependents":
                "Dependents",

            "tenure":
                "Tenure",

            "PhoneService":
                "Phone Service",

            "MultipleLines":
                "Multiple Lines",

            "InternetService":
                "Internet Service",

            "OnlineSecurity":
                "Online Security",

            "OnlineBackup":
                "Online Backup",

            "DeviceProtection":
                "Device Protection",

            "TechSupport":
                "Tech Support",

            "StreamingTV":
                "Streaming TV",

            "StreamingMovies":
                "Streaming Movies",

            "Contract":
                "Contract",

            "PaperlessBilling":
                "Paperless Billing",

            "PaymentMethod":
                "Payment Method",

            "MonthlyCharges":
                "Monthly Charges",

            "TotalCharges":
                "Total Charges"
        }


        # --------------------------------------------
        # GROUP SHAP BACK TO ORIGINAL 19 FEATURES
        # --------------------------------------------

        def get_original_feature_name(
            transformed_feature
        ):

            feature = str(
                transformed_feature
            )


            # Remove possible sklearn transformer prefix.
            if "__" in feature:

                clean_feature = (
                    feature.split(
                        "__",
                        1
                    )[1]
                )

            else:

                clean_feature = feature


            # Numerical features already use their
            # original names.
            if clean_feature in [
                "tenure",
                "MonthlyCharges",
                "TotalCharges"
            ]:

                return clean_feature


            # Standard transformed category format:
            # Feature=Category
            if "=" in clean_feature:

                return clean_feature.split(
                    "=",
                    1
                )[0]


            # Backup handling for an underscore format.
            for original_feature in sorted(
                customer_data.keys(),
                key=len,
                reverse=True
            ):

                if clean_feature == original_feature:

                    return original_feature


                if clean_feature.startswith(
                    f"{original_feature}_"
                ):

                    return original_feature


            return clean_feature


        def format_original_customer_value(
            original_feature
        ):

            value = customer_data.get(
                original_feature,
                "Unknown"
            )


            # Convert SeniorCitizen from 0/1 into Yes/No.
            if original_feature == "SeniorCitizen":

                return (
                    "Yes"
                    if value == 1
                    else "No"
                )


            # Show tenure with its unit.
            if original_feature == "tenure":

                return (
                    f"{int(value)} months"
                )


            # Show charge values to two decimal places.
            if original_feature in [
                "MonthlyCharges",
                "TotalCharges"
            ]:

                return (
                    f"{float(value):.2f}"
                )


            return str(
                value
            )


        def make_grouped_factor_label(
            original_feature
        ):

            feature_label = (
                readable_feature_names.get(
                    original_feature,
                    original_feature
                )
            )


            customer_value = (
                format_original_customer_value(
                    original_feature
                )
            )


            return (
                f"{feature_label} = {customer_value}"
            )


        # Map transformed features back to their
        # original customer features.
        local_explanation[
            "Original Feature"
        ] = local_explanation[
            "Feature"
        ].apply(
            get_original_feature_name
        )


        # One original categorical feature can become several
        # one-hot encoded model features.
        #
        # Sum their SHAP values so the dashboard shows one
        # contribution for each original customer feature.
        grouped_explanation = (
            local_explanation
            .groupby(
                "Original Feature",
                sort=False,
                as_index=False
            )[
                "SHAP Contribution"
            ]
            .sum()
        )


        # Calculate absolute contribution.
        grouped_explanation[
            "Absolute Contribution"
        ] = (
            grouped_explanation[
                "SHAP Contribution"
            ].abs()
        )


        # Show contribution direction.
        grouped_explanation[
            "Direction"
        ] = np.where(
            grouped_explanation[
                "SHAP Contribution"
            ] > 0,
            "Towards Churn",
            "Towards Remaining"
        )


        # Create readable labels.
        grouped_explanation[
            "Factor"
        ] = grouped_explanation[
            "Original Feature"
        ].apply(
            make_grouped_factor_label
        )


        # Sort strongest contributions first.
        grouped_explanation = (
            grouped_explanation
            .sort_values(
                "Absolute Contribution",
                ascending=False
            )
            .reset_index(
                drop=True
            )
        )


        # ---------------------------
        # SHOW MAIN SHAP FACTORS
        # ---------------------------

        st.write(
            "**Main factors influencing this prediction:**"
        )


        st.caption(
            "For categorical variables, SHAP contributions from the one-hot "
            "encoded categories are combined back to the original customer "
            "feature for display. This makes the explanation easier to read "
            "without changing the model prediction or the total SHAP contribution."
        )


        display_explanation = (
            grouped_explanation[
                [
                    "Factor",
                    "SHAP Contribution",
                    "Direction"
                ]
            ]
            .head(
                10
            )
            .copy()
        )


        display_explanation[
            "SHAP Contribution"
        ] = (
            display_explanation[
                "SHAP Contribution"
            ].round(
                4
            )
        )


        st.dataframe(
            display_explanation,
            use_container_width=True,
            hide_index=True
        )


        # ---------------------
        # SHAP WATERFALL PLOT
        # ---------------------

        st.write(
            "**Individual SHAP explanation:**"
        )


        # -------------------------------------------
        # CALCULATE f(x) AND ITS PROBABILITY
        # -------------------------------------------

        # SHAP explains the XGBoost model output on the
        # log-odds scale.
        #
        # f(x) = baseline + sum of SHAP contributions.
        base_value = float(
            np.asarray(
                customer_shap_values[
                    0
                ].base_values
            ).reshape(
                -1
            )[0]
        )


        fx_value = (
            base_value
            + float(
                np.sum(
                    customer_shap_values[
                        0
                    ].values
                )
            )
        )


        # Convert log-odds into probability using
        # the logistic / sigmoid transformation.
        fx_probability = (
            1.0
            /
            (
                1.0
                + np.exp(
                    -fx_value
                )
            )
        )


        # ------------------------------------
        # SHORT LOG-ODDS EXPLANATION
        # ------------------------------------

        # This note automatically changes for every
        # customer prediction.
        st.caption(
            f"SHAP values and f(x) are shown on the model's log-odds scale. "
            f"For this customer, f(x) = {fx_value:.3f} corresponds to a churn "
            f"probability of {fx_probability * 100:.2f}%, matching the prediction "
            f"shown above."
        )


        # Create the grouped SHAP explanation used
        # for the waterfall display.
        grouped_shap_explanation = shap.Explanation(
            values=(
                grouped_explanation[
                    "SHAP Contribution"
                ]
                .to_numpy()
            ),

            base_values=(
                customer_shap_values[
                    0
                ].base_values
            ),

            feature_names=(
                grouped_explanation[
                    "Factor"
                ]
                .astype(
                    str
                )
                .tolist()
            )
        )


        # Display the ten strongest original features.
        #
        # Remaining features are grouped into
        # "other features".
        shap.plots.waterfall(
            grouped_shap_explanation,
            max_display=11,
            show=False
        )


        # Get the Matplotlib figure created by SHAP.
        shap_figure = plt.gcf()


        # Give the figure enough room for the longer
        # readable labels.
        shap_figure.set_size_inches(
            12,
            7.5
        )


        # Prevent labels, axes and text from being cut off.
        shap_figure.tight_layout()


        # Display the complete waterfall plot.
        st.pyplot(
            shap_figure,
            clear_figure=True,
            use_container_width=True
        )


        # Short direction explanation.
        st.caption(
            "Positive SHAP values push the prediction towards churn, while negative "
            "SHAP values push it towards remaining."
        )


# ======================
# MODEL COMPARISON TAB
# ======================

with comparison_tab:

    st.subheader(
        "Model Comparison and Evaluation Metrics"
    )


    st.write(
        """
        The table below shows the performance of the six tuned model variants
        on the independent test dataset. These are fixed experimental results
        produced during model development; the dashboard does not retrain the
        models when this tab is opened.
        """
    )


    # -----------------------
    # FINAL TEST-SET RESULTS
    # -----------------------

    # These values are the fixed results from the completed
    # independent test-set evaluation in the dissertation.
    # The dashboard displays them only; it does not retrain the models.
    comparison_results = pd.DataFrame(
        {
            "Model": [
                "Logistic Regression - without resampling",
                "Logistic Regression - SMOTENC",
                "Random Forest - without resampling",
                "Random Forest - SMOTENC",
                "XGBoost - without resampling",
                "XGBoost - SMOTENC"
            ],

            "Accuracy": [
                0.8045,
                0.7306,
                0.7946,
                0.7626,
                0.7939,
                0.7512
            ],

            "Precision": [
                0.6495,
                0.4956,
                0.6403,
                0.5420,
                0.6382,
                0.5221
            ],

            "Recall": [
                0.5749,
                0.7513,
                0.5187,
                0.6898,
                0.5187,
                0.7567
            ],

            "F1-score": [
                0.6099,
                0.5972,
                0.5731,
                0.6071,
                0.5723,
                0.6179
            ],

            "ROC-AUC": [
                0.8359,
                0.8280,
                0.8321,
                0.8243,
                0.8403,
                0.8324
            ],

            "PR-AUC": [
                0.6209,
                0.6134,
                0.6348,
                0.6214,
                0.6534,
                0.6319
            ]
        }
    )


    # Display evaluation metrics to four decimal places.
    st.dataframe(
        comparison_results.style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-score": "{:.4f}",
                "ROC-AUC": "{:.4f}",
                "PR-AUC": "{:.4f}"
            }
        ),
        use_container_width=True,
        hide_index=True
    )


    st.caption(
        "Models labelled 'without resampling' did not use class-imbalance resampling. "
        "SMOTENC variants used training-only resampling."
    )


    # Explain how the final model was selected.
    st.markdown(
        """
        **Final model selection:** XGBoost-SMOTENC achieved the highest mean
        cross-validation F1-score (0.6364) and was selected provisionally before
        the independent test set was examined. On the test set it achieved a
        recall of 0.7567 and an F1-score of 0.6179.
        """
    )


    # -------------------------------------
    # INTERACTIVE MODEL COMPARISON CHART
    # -------------------------------------

    st.write(
        "Choose an evaluation metric to compare"
    )


    metric_to_plot = st.selectbox(
        "Evaluation metric",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "ROC-AUC",
            "PR-AUC"
        ],
        label_visibility="collapsed"
    )


    chart_results = comparison_results.copy()


    # Use shorter chart labels.
    chart_results[
        "Chart Label"
    ] = [
        "LR - No resampling",
        "LR - SMOTENC",
        "RF - No resampling",
        "RF - SMOTENC",
        "XGB - No resampling",
        "XGB - SMOTENC"
    ]


    chart_data = chart_results.set_index(
        "Chart Label"
    )[
        [
            metric_to_plot
        ] 
    ]


    # Keep the original Streamlit chart with
    # the black background.
    st.bar_chart(
        chart_data,
        use_container_width=True
    )


    st.caption(
        "LR = Logistic Regression, RF = Random Forest, "
        "and XGB = XGBoost. The chart uses the same "
        "independent test-set values shown in the table above."
    )


# -------------------
# DASHBOARD FOOTNOTE
# -------------------

st.divider()


st.caption(
    """
    This dashboard is an academic prototype developed using
    the IBM Telco Customer Churn dataset.

    Predictions represent model estimates and should not be
    interpreted as causal explanations or operational business decisions.
    """
)