import streamlit as st
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Dataset
df = sns.load_dataset("penguins")

# Fill Missing Values
df['bill_length_mm'] = df['bill_length_mm'].fillna(df['bill_length_mm'].median())
df['bill_depth_mm'] = df['bill_depth_mm'].fillna(df['bill_depth_mm'].median())
df['flipper_length_mm'] = df['flipper_length_mm'].fillna(df['flipper_length_mm'].median())
df['body_mass_g'] = df['body_mass_g'].fillna(df['body_mass_g'].median())

# Fill sex with mode
df['sex'] = df['sex'].fillna(df['sex'].mode()[0])

# Encode target
df['sex'] = df['sex'].map({
    'Male': 0,
    'Female': 1
})

# Features
X = df[['bill_length_mm',
        'bill_depth_mm',
        'flipper_length_mm',
        'body_mass_g']]

# Target
y = df['sex']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Accuracy
accuracy = accuracy_score(y_test, model.predict(X_test))

# Streamlit UI
st.title("Penguin Gender Prediction")

st.write(f"Model Accuracy: {accuracy:.2%}")

bill_length = st.number_input(
    "Bill Length (mm)",
    value=45.0
)

bill_depth = st.number_input(
    "Bill Depth (mm)",
    value=17.0
)

flipper_length = st.number_input(
    "Flipper Length (mm)",
    value=200.0
)

body_mass = st.number_input(
    "Body Mass (g)",
    value=4000.0
)

if st.button("Predict"):

    input_df = pd.DataFrame({
        'bill_length_mm': [bill_length],
        'bill_depth_mm': [bill_depth],
        'flipper_length_mm': [flipper_length],
        'body_mass_g': [body_mass]
    })

    prediction = model.predict(input_df)

    if prediction[0] == 1:
        st.success("Female Penguin")
    else:
        st.success("Male Penguin")