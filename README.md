# 💼 Income Classification using Machine Learning

![Python](https://img.shields.io/badge/Python-3.9-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Deployment-Streamlit-red?logo=streamlit)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

## 📌 Overview
This project predicts whether an individual earns **more than $50K per year** based on demographic and employment-related features using machine learning techniques.

The solution follows a complete ML pipeline including data preprocessing, model training, evaluation, and deployment using Streamlit.

---

## 🎯 Problem Statement
Build a classification model that can accurately predict income category:
- `<=50K`
- `>50K`

based on features such as age, education, occupation, working hours, etc.

---

## 📊 Dataset Information
- Dataset: Adult Census Income Dataset
- Type: Structured (Tabular Data)
- Target Variable: `income`

### Features include:
- Age
- Workclass
- Education
- Occupation
- Marital Status
- Hours per week
- Gender
- Native country

---

## ⚙️ Project Workflow

### 1️⃣ Data Preprocessing
- Handled missing values
- Encoded categorical variables using One-Hot Encoding
- Feature scaling (where required)

### 2️⃣ Exploratory Data Analysis (EDA)
- Analyzed income distribution
- Identified key influencing features
- Checked correlations

### 3️⃣ Feature Engineering
- Transformed categorical variables
- Removed redundant features
- Improved feature representation

---

## 🤖 Models Used
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting / XGBoost

---

## 📈 Model Evaluation

The models were evaluated using:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score

---

## 🚀 Deployment (Streamlit App)

A user-friendly interface built using Streamlit allows users to input details such as:
- Age
- Education
- Occupation
- Work hours per week

👉 The app predicts whether income is:
- `<=50K`
- `>50K`

---

## 💻 Installation & Usage

### Step 1: Clone the repository
```bash
git clone https://github.com/your-username/income-classification.git
cd income-classification
