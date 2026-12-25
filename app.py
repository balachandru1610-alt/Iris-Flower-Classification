
import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="centered"
)

# Load model safely
@st.cache_resource
def load_model():
    return joblib.load("iris_model.joblib")

@st.cache_resource
def load_features():
    return joblib.load("feature_names.joblib")

# Application title
st.title("🌸 Iris Flower Classification")

st.write(
    "Predict Iris flower species using "
    "a trained Random Forest model."
)

st.divider()

# Check model files
if not os.path.exists("iris_model.joblib"):
    st.error("Model file is missing!")
    st.stop()

if not os.path.exists("feature_names.joblib"):
    st.error("Feature names file is missing!")
    st.stop()

# Input section
st.header("Enter Flower Measurements")

sepal_length = st.slider(
    "Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1
)

sepal_width = st.slider(
    "Sepal Width (cm)", 2.0, 4.5, 3.0, 0.1
)

petal_length = st.slider(
    "Petal Length (cm)", 1.0, 7.0, 4.0, 0.1
)

petal_width = st.slider(
    "Petal Width (cm)", 0.1, 2.5, 1.2, 0.1
)

st.divider()

# Prediction
if st.button("Predict Flower Species", type="primary"):

    try:
        model = load_model()
        features = load_features()

        # Validate feature count and names
        expected_features = [
            "sepal length (cm)",
            "sepal width (cm)",
            "petal length (cm)",
            "petal width (cm)"
        ]

        if features != expected_features:
            st.error("Feature names or feature order mismatch!")
            st.stop()

        # Prepare input
        input_data = pd.DataFrame(
            [[sepal_length, sepal_width,
              petal_length, petal_width]],
            columns=features
        )

        # Validate input
        if input_data.isnull().values.any():
            st.warning("Please enter valid measurements.")
            st.stop()

        # Prediction
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        flower_names = [
            "Setosa",
            "Versicolor",
            "Virginica"
        ]

        predicted_flower = flower_names[prediction]
        confidence = probabilities[prediction] * 100

        # Display results
        st.success("Prediction completed successfully!")

        st.subheader("Predicted Flower")
        st.title(f"🌸 {predicted_flower}")

        st.metric(
            "Prediction Probability",
            f"{confidence:.2f}%"
        )

        # Probability chart
        probability_df = pd.DataFrame({
            "Flower Species": flower_names,
            "Probability": probabilities * 100
        })

        st.subheader("Class Probabilities")
        st.bar_chart(
            probability_df.set_index("Flower Species")
        )

    except FileNotFoundError:
        st.error("Required model file could not be loaded.")

    except Exception as e:
        st.error(f"Something went wrong: {e}")

# Educational information
st.divider()

st.subheader("About This Project")

st.write("""
- Algorithm: Random Forest Classifier
- Dataset: Iris Dataset
- Input Features: 4
- Output Classes: 3
- Framework: Streamlit
""")

st.caption(
    "Educational Machine Learning project. "
    "Predictions are model estimates, not guaranteed results."
)
