# Iris Flower Classification

## Project Overview
This project is an interactive Machine Learning web application that predicts Iris flower species using a trained Random Forest Classifier.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit

## Dataset
The Iris dataset contains 150 samples, 4 input features, and 3 flower categories:
- Setosa
- Versicolor
- Virginica

## Input Features
1. Sepal Length (cm)
2. Sepal Width (cm)
3. Petal Length (cm)
4. Petal Width (cm)

## Machine Learning Algorithm
Random Forest Classifier

## Application Features
- Interactive measurement sliders
- Live flower species prediction
- Prediction probability
- Class probability chart
- Error handling and feature validation

## How to Run

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Project Files
- `app.py` – Streamlit application
- `iris_model.joblib` – Trained model
- `feature_names.joblib` – Input feature names
- `requirements.txt` – Required Python packages
- `prediction_screenshot.png` – Application prediction screenshot

## Disclaimer
This project is developed for educational purposes.
