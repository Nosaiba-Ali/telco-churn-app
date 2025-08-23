import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ======================
# تحميل الموديلات
# ======================
models = {
    "Logistic Regression": joblib.load("log_reg.pkl"),
    "Decision Tree": joblib.load("decision_tree.pkl"),
    "Random Forest": joblib.load("random_forest.pkl"),
    "Gradient Boosting": joblib.load("gradient_boosting.pkl"),
    "XGBoost": joblib.load("xgboost.pkl"),
    "Naive Bayes": joblib.load("naive_bayes.pkl"),
    "SVM": joblib.load("svm_linear.pkl"),
    
    "KNN": joblib.load("knn.pkl"),
}

# ======================
# UI
# ======================
st.set_page_config(page_title="Customer Churn Prediction", layout="wide")
st.title("📊 Telco Customer Churn Prediction")

# اختيار الموديل
model_choice = st.selectbox("Choice the model:", list(models.keys()))
model = models[model_choice]

st.markdown("### Enter the customer data:")

# ======================
# إدخالات المستخدم
# ======================
gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])
tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
phone_service = st.selectbox("Phone Service", ["Yes", "No"])
multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
payment_method = st.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)
monthly = st.number_input("Monthly Charges", min_value=0.0, max_value=200.0, value=70.0)
total = st.number_input("Total Charges", min_value=0.0, value=1000.0)

# ======================
# تجهيز DataFrame واحد للـ Input
# ======================
input_dict = {
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly,
    "TotalCharges": total,
}

input_data = pd.DataFrame([input_dict])

# ======================
# Preprocessing
# ======================

# تحويل TotalCharges لـ numeric
input_data["TotalCharges"] = pd.to_numeric(input_data["TotalCharges"], errors="coerce")
input_data["TotalCharges"].fillna(input_data["TotalCharges"].median(), inplace=True)

# Encode categorical columns (One-Hot like training)
categorical_cols = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod"
]
input_data = pd.get_dummies(input_data, columns=categorical_cols, drop_first=True)

# إعادة ترتيب الأعمدة زي التدريب
# مهم جدًا: استخدم نفس ترتيب x_train.columns وقت ما حفظتي الموديل
# هنا نفترض إن عندك ملف columns.pkl فيه الأعمدة بالترتيب الصحيح
try:
    feature_columns = joblib.load("columns.pkl")
    for col in feature_columns:
        if col not in input_data.columns:
            input_data[col] = 0
    input_data = input_data[feature_columns]
except:
    st.warning("⚠️ Missing columns.pkl, predictions might fail if columns mismatch")

# ======================
# Prediction
# ======================
if st.button("🔮 Predict"):
    try:
        pred = model.predict(input_data)
        result = "Churn" if pred[0] == 1 else "No Churn"
        st.success(f"✅ Prediction: {result}")
    except Exception as e:
        st.error(f"⚠️ Error: {e}")
