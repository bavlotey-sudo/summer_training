import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

st.title("Height Weight Prediction")

try:
    df = pd.read_csv("height-weight.csv")

    st.write("Dataset Loaded Successfully")
    st.write(df.head())

    # Check columns
    st.write("Columns:", list(df.columns))

    # Replace these names with your actual column names
    X = df.iloc[:, [0]]
    y = df.iloc[:, 1]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    height = st.number_input(
        "Enter Height",
        min_value=float(X.min().values[0]),
        max_value=float(X.max().values[0]),
        value=float(X.mean().values[0])
    )

    if st.button("Predict"):

        pred = model.predict([[height]])

        st.success(
            f"Predicted Weight: {pred[0]:.2f}"
        )

except Exception as e:
    st.error(e)