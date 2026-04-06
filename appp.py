
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="Anomaly Detection System", layout="wide")

# Title
st.markdown("<h1 style='text-align: center; color: #4CAF50;'>Anomaly Detection System</h1>", unsafe_allow_html=True)

# Upload file
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    
    st.subheader("Dataset Preview")
    st.write(df.head())

    # Select numeric columns
    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

    if len(numeric_columns) == 0:
        st.error("No numeric columns found!")
    else:
        selected_column = st.selectbox("Select Column for Anomaly Detection", numeric_columns)

        contamination = st.slider("Contamination (Anomaly %)", 0.01, 0.5, 0.1)

        if st.button("Detect Anomalies"):
            model = IsolationForest(contamination=contamination, random_state=42)
            df['anomaly'] = model.fit_predict(df[[selected_column]])

            anomalies = df[df['anomaly'] == -1]

            st.subheader("Anomalies Found")
            st.write(anomalies)

            # Plot
            fig, ax = plt.subplots()
            ax.scatter(df.index, df[selected_column], label="Normal")
            ax.scatter(anomalies.index, anomalies[selected_column], color='red', label="Anomaly")
            ax.legend()

            st.pyplot(fig)

else:
    st.info("Please upload a CSV file to begin.")