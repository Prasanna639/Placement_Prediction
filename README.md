
# Student Placement Prediction using Logistic Regression

## Overview

This project demonstrates a Machine Learning classification
system that predicts student placement status using
Logistic Regression.

The application accepts student academic details and
estimates placement probability.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

## Features

- Dataset generation
- Data preprocessing
- Logistic Regression model training
- Model evaluation
- Placement probability prediction
- Streamlit web interface

## Project Structure

Student-Placement-Prediction/
├── data/
├── models/
├── generate_data.py
├── train_model.py
├── app.py
├── requirements.txt
└── README.md

## How to Run

1. Clone the repository.
2. Create a virtual environment.
3. Install dependencies.
4. Generate the dataset.
5. Train the model.
6. Run the Streamlit application.

## Commands

```bash
python -m venv .venv
```

Activate the environment, then:

```bash
pip install -r requirements.txt
python generate_data.py
python train_model.py
streamlit run app.py
```

## Dataset Disclaimer

The current dataset is synthetic and generated
for demonstration and learning purposes.

The model's performance should not be interpreted
as real-world placement prediction accuracy.
