import streamlit as st
import pandas as pd
import joblib

model = joblib.load('heart_KNN.pkl')
scaler = joblib.load('scaler.pkl')
columnss = joblib.load('column.pkl')

st.title('Check your chances of HEART DISEASES --by Pavan MEESALA')
st.markdown('Provide the following details')

age = st.slider('AGE', 18, 100, 40)
sex = st.selectbox('SEX', ['M', 'F'])
chest_pain = st.selectbox('CHEST_PAIN_TYPE', ['ATA', 'NAP', 'TA', 'ASY'])
restin_BP = st.number_input('RESTING_BLOOD_PRESSURE (mm hg)', 80, 200, 120)
cholesterol = st.number_input('CHOLESTEROL (mg/dl)', 100, 600, 200)
fasting_BP = st.selectbox('Fasting Blood Sugar > 120', [0, 1])
resting_ecg = st.selectbox('Resting ECG', ['NORMAL', 'ST', 'LVH'])
max_HR = st.slider('MAX HEART RATE', 60, 220, 150)
exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"])
oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])


if st.button("Predict"):

    # Create a raw input dictionary
    raw_input = {
        'Age': age,
        'RestingBP': restin_BP,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_BP,
        'MaxHR': max_HR,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    # Create input dataframe
    input_df = pd.DataFrame([raw_input])

    # Fill in missing columns with 0s
    for col in columnss:
        if col not in input_df.columns:
            input_df[col] = 0

    # Reorder columns
    input_df = input_df[columnss]

    # Scale the input
    scaled_input = scaler.transform(input_df)

    # Make prediction
    prediction = model.predict(scaled_input)[0]

    # Show result
    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")