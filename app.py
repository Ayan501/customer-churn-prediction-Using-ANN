import streamlit as st
import numpy as np
import tensorflow as tf
import pickle
import pandas as pd

with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender = pickle.load(file)

with open('onehot_encoder_geo.pkl','rb') as file:
    onehot_encoder_geo = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)


model =tf.keras.models.load_model(
    'model.h5'
)

st.title(
    "Customer Churn Prediction"
)
Geography  = st.selectbox("Geography",onehot_encoder_geo.categories_[0])
gender = st.selectbox('Gender',label_encoder_gender.classes_)
balance = st.number_input('Balance')
credit_score = st.number_input("Credit Score")
age = st.slider("Age", 18, 95, 30)
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure', 0, 10, 5)
number_of_product = st.slider('Number of Products', 1, 4, 1)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])

input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [number_of_product],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary],
})
geo_encoded = onehot_encoder_geo.transform(
    pd.DataFrame({'Geography': [Geography]})
)
geo_encoded_df = pd.DataFrame(
    geo_encoded.toarray(),
    columns=onehot_encoder_geo.get_feature_names_out(['Geography'])
)
input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

input_scale = scaler.transform(input_data)

prediction = model.predict(input_scale)
prediction_proba  = prediction[0][0]

st.write(f"Churn probability: {prediction_proba:.2%}")

if prediction_proba > 0.5:
    st.error("Customer is likely to churn")
else:
    st.success("Customer is not likely to churn")
