🩺 Diabetes Prediction Project

A machine learning project that predicts the likelihood of diabetes based on diagnostic health measurements.

This dataset originates from the National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK) and is commonly known as the Pima Indians Diabetes Dataset.

📌 Project Overview

The goal of this project is to build a binary classification model that predicts whether a patient has diabetes based on medical attributes.

Problem Type: Binary Classification

Target Variable: Outcome

1 → Diabetic

0 → Non-Diabetic

📊 Dataset Information

Number of Samples: 768

Number of Features: 8 numerical features

Target Classes: 2

Each row represents one female patient (age 21+) of Pima Indian heritage.

🧾 Features Description
Feature	Description
Pregnancies	Number of times pregnant
Glucose	Plasma glucose concentration
BloodPressure	Diastolic blood pressure (mm Hg)
SkinThickness	Triceps skin fold thickness (mm)
Insulin	2-hour serum insulin (mu U/ml)
BMI	Body Mass Index
DiabetesPedigreeFunction	Family history impact score
Age	Age in years
Outcome	Diabetes diagnosis (0 or 1)
⚙️ Project Workflow
1️⃣ Data Preprocessing

Handle zero values (treated as missing data)

Feature scaling (StandardScaler / MinMaxScaler)

Train-test split

Optional: Class imbalance handling (SMOTE)

2️⃣ Exploratory Data Analysis (EDA)

Correlation heatmap

Distribution plots

Outlier detection

Feature importance analysis

3️⃣ Model Building

Common models used:

Logistic Regression

Decision Tree

Random Forest

Support Vector Machine

Neural Networks

4️⃣ Model Evaluation

Accuracy

Precision

Recall

F1-score

ROC-AUC Curve

Confusion Matrix

📈 Example Results
Model	Accuracy
Logistic Regression	~75–78%
Random Forest	~80–85%

(Results may vary depending on preprocessing and tuning.)
