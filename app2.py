import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

st.title("🔍 Anomaly Detection System (Row-Based)")

# Upload dataset
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("📄 Dataset Preview")
    st.write(df.head())

    # Use only numeric columns
    X = df.select_dtypes(include=[np.number])

    st.write("✅ Using numeric columns for detection:")
    st.write(X.columns.tolist())

    # Train model
    model = IsolationForest(contamination=0.1, random_state=42)
    model.fit(X)

    # Predict for all rows
    preds = model.predict(X)

    # Convert: -1 → anomaly, 1 → normal
    df["Prediction"] = np.where(preds == -1, "Anomaly", "Normal")

    st.subheader("📊 Row-wise Results")
    st.write(df)

    # Totals
    st.subheader("📦 Summary")

    total_rows = len(df)
    anomalies = (df["Prediction"] == "Anomaly").sum()
    normal = (df["Prediction"] == "Normal").sum()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rows", total_rows)
    col2.metric("Anomalies", anomalies)
    col3.metric("Normal", normal)

    # Manual row input
    st.subheader("✍️ Test Single Row Input")

    input_data = []
    for col in X.columns:
        val = st.number_input(f"Enter {col}", value=float(X[col].mean()))
        input_data.append(val)

    if st.button("Predict Row"):
        input_array = np.array(input_data).reshape(1, -1)
        pred = model.predict(input_array)

        if pred[0] == -1:
            st.error("⚠️ Anomaly Detected")
        else:
            st.success("✅ Normal Row") 