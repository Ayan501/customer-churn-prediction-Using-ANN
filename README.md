#  Customer Churn Prediction Using ANN

A complete end-to-end machine learning project that predicts whether a bank customer will churn (leave the bank) using an Artificial Neural Network. The project includes data preprocessing, model training, and a deployed interactive web application built with Streamlit.

---

##  Live Demo

> *(Deploy on Streamlit Cloud and add link here)*

---

##  Problem Statement

Customer churn is a critical problem for banks. Losing a customer is far more expensive than retaining one. This project builds a deep learning model that predicts the probability of a customer churning based on their profile and account details — allowing banks to take proactive retention measures.

---

##  Project Structure

```
customer-churn-prediction-Using-ANN/
│
├── Churn_Modelling.csv          # Dataset (10,000 bank customer records)
├── experiment.ipynb             # EDA, preprocessing & ANN model training
├── prediction.ipynb             # Prediction pipeline on new data
├── app.py                       # Streamlit web application
├── model.h5                     # Trained Keras ANN model
├── scaler.pkl                   # Fitted StandardScaler
├── label_encoder_gender.pkl     # Fitted LabelEncoder for Gender
├── onehot_encoder_geo.pkl       # Fitted OneHotEncoder for Geography
└── requirements.txt             # Project dependencies
```

---

##  Model Architecture

- **Type:** Artificial Neural Network (ANN)
- **Framework:** TensorFlow / Keras
- **Input Features:** Credit Score, Geography, Gender, Age, Tenure, Balance, Number of Products, Has Credit Card, Is Active Member, Estimated Salary
- **Output:** Churn probability (binary classification)

---

##  Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Deep Learning | TensorFlow, Keras |
| Data Processing | Pandas, NumPy, Scikit-learn |
| Web App | Streamlit |
| Serialization | Pickle |

---

##  ML Pipeline

1. **Data Loading** — Churn Modelling dataset with 10,000 records
2. **EDA & Preprocessing** — Handled categorical features, scaled numerical features
3. **Feature Engineering** — Label Encoding (Gender), One-Hot Encoding (Geography), StandardScaler
4. **Model Training** — ANN trained using Keras Sequential API
5. **Model Persistence** — Saved model as `model.h5` and encoders/scaler as `.pkl` files
6. **Web Deployment** — Streamlit app for real-time churn prediction

---

##  How to Run Locally

**1. Clone the repository**
```bash
git clone https://github.com/Ayan501/customer-churn-prediction-Using-ANN.git
cd customer-churn-prediction-Using-ANN
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the Streamlit app**
```bash
streamlit run app.py
```

**4. Open in browser**
```
http://localhost:8501
```

---

## 📊 Input Features

| Feature | Description |
|---|---|
| Credit Score | Customer's credit score |
| Geography | Country (France / Germany / Spain) |
| Gender | Male / Female |
| Age | Customer age (18–95) |
| Tenure | Years with the bank (0–10) |
| Balance | Account balance |
| Number of Products | Bank products used (1–4) |
| Has Credit Card | 0 = No, 1 = Yes |
| Is Active Member | 0 = No, 1 = Yes |
| Estimated Salary | Annual estimated salary |

---

##  Output

- **Churn Probability** — Displayed as a percentage
- **Prediction** — "Customer is likely to churn" or "Customer is not likely to churn"

---

## 👨 Author

**Ayan** — https://github.com/Ayan501