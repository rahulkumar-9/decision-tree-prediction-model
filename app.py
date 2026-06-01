import streamlit as st
import pandas as pd
import pickle
import numpy as np


model=pickle.load(open('best_decision_tree.pkl', 'rb'))
st.title("hospital noshow prediction")
st.write("full patient details")
gender=st.radio("gender",('male','female'))
age=st.slider("age",min_value=0, max_value=100, value=30)
scholarship=st.selectbox("scholarship",('yes','no'))
hypertension=st.selectbox("hypertension",('yes','no'))
diabetes=st.selectbox("diabetes",('yes','no'))
alcoholism=st.selectbox("alcoholism",('yes','no'))
handicap=st.selectbox("handicap",('yes','no'))
sms_received=st.selectbox("sms_received",('yes','no'))
waiting_time=st.slider("waiting_time",min_value=0, max_value=100, value=10)
#convert
gender=1 if gender=='male' else 0
scholarship=1 if scholarship=='yes' else 0
hypertension=1 if hypertension=='yes' else 0
diabetes=1 if diabetes=='yes' else 0
alcoholism=1 if alcoholism=='yes' else 0
handicap=1 if handicap=='yes' else 0
sms_received=1 if sms_received=='yes' else 0
if st.button("Predict"):
    data = np.array([[gender, age, scholarship, hypertension, diabetes, alcoholism, handicap, sms_received, waiting_time]])
    try:
        # prefer probabilities so we can show both class chances and interpret correctly
        if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
            proba = model.predict_proba(data)[0]
            class_prob = dict(zip(model.classes_, proba))
            # try numeric classes 0/1 first, fall back to string labels
            prob_show = class_prob.get(0, class_prob.get("No", 0))
            prob_noshow = class_prob.get(1, class_prob.get("Yes", 0))
            st.write(f"Probability patient WILL show up (No): {prob_show:.3f}")
            st.write(f"Probability patient will NOT show up (Yes): {prob_noshow:.3f}")
            if prob_noshow > prob_show:
                st.write("The patient will not show up for the appointment.")
            else:
                st.write("The patient will show up for the appointment.")
        else:
            prediction = model.predict(data)
            pred = prediction[0]
            if isinstance(pred, str):
                if pred.lower() in ("yes", "y", "true", "1", "no-show"):
                    st.write("The patient will not show up for the appointment.")
                else:
                    st.write("The patient will show up for the appointment.")
            else:
                # numeric prediction: assume 1 means no-show
                if int(pred) == 1:
                    st.write("The patient will not show up for the appointment.")
                else:
                    st.write("The patient will show up for the appointment.")
    except Exception as e:
        st.error(f"Prediction error: {e}")