# Machine Learning Assignment 2  
## Bank Marketing Classification – M.Tech (AIML/DSE)

---

## 📌 Problem Statement

The objective of this project is to predict whether a customer will subscribe to a term deposit using multiple machine learning classification models.

This project implements six different classification models and compares their performance using multiple evaluation metrics. The final solution is deployed as an interactive Streamlit web application.

---

## 📊 Dataset Description

- Dataset Name: Bank Marketing Dataset  
- Source: UCI Machine Learning Repository  
- Total Instances: 45,211  
- Total Features: 16  
- Target Variable: `y` (Yes/No)  
- Problem Type: Binary Classification  

The dataset is imbalanced, with a higher number of “No” responses compared to “Yes”.

---

## 🤖 Machine Learning Models Implemented

1. Logistic Regression  
2. Decision Tree Classifier  
3. K-Nearest Neighbor (KNN)  
4. Naive Bayes (Gaussian)  
5. Random Forest (Ensemble)  
6. XGBoost (Ensemble)

All models were tuned using cross-validation and evaluated using multiple performance metrics.

---

## 📈 Model Comparison Table

| Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|--------|----------|------|-----------|--------|----------|------|
| Logistic Regression | 0.809 | 0.876 | 0.358 | 0.801 | 0.495 | 0.447 |
| Decision Tree | 0.834 | 0.846 | 0.397 | 0.800 | 0.531 | 0.484 |
| KNN | 0.892 | 0.808 | 0.571 | 0.316 | 0.407 | 0.372 |
| Naive Bayes | 0.844 | 0.815 | 0.365 | 0.448 | 0.403 | 0.317 |
| Random Forest | 0.890 | 0.918 | 0.523 | 0.671 | 0.588 | 0.531 |
| XGBoost | 0.909 | 0.931 | 0.655 | 0.474 | 0.550 | 0.509 |

---

## 🔍 Model Performance Observations

### Logistic Regression
Performed well as a baseline model with high recall but relatively low precision.

### Decision Tree
Improved F1 score compared to Logistic Regression but may be prone to overfitting.

### KNN
Achieved high accuracy but low recall, indicating poor detection of the minority class.

### Naive Bayes
Moderate performance due to strong independence assumptions.

### Random Forest
Achieved the best balanced performance with the highest F1 score and MCC. Demonstrates strong handling of class imbalance.

### XGBoost
Achieved the highest accuracy and AUC score, showing strong predictive capability, though slightly lower recall compared to Random Forest.

---

## 🏆 Best Model Selection

Although XGBoost achieved the highest Accuracy and AUC, Random Forest achieved the highest F1 Score and MCC. 

Since the dataset is imbalanced, F1 Score and MCC are more reliable performance indicators. Therefore, Random Forest is considered the best overall model.

---

## 🚀 Streamlit Web Application Features

- Upload CSV dataset
- Select model from dropdown
- Display confusion matrix
- Display classification report
- Interactive user interface

---

## 📂 Project Structure

```
ml-assignment-2/
│
├── app.py
├── requirements.txt
├── README.md
│
├── model/
│   ├── train_models.py
│   └── saved_models/
│
└── data/
```

---

## 🌐 Deployment

The application is deployed on Streamlit Community Cloud and can be accessed via the live link provided in the submission.

---

## 📌 Conclusion

This project demonstrates end-to-end machine learning workflow including:

- Data preprocessing  
- Model training and tuning  
- Performance evaluation  
- Model comparison  
- Web application development  
- Cloud deployment  

The results show that ensemble models, particularly Random Forest and XGBoost, perform best for this classification problem.