import streamlit as st
import pickle
import numpy as np


# load model
model = pickle.load(
    open(
        "models/salary_model.pkl",
        "rb"
    )
)


st.title("Salary Prediction System")


# Experience

experience = st.number_input(
    "Years of Experience",
    min_value=0,
    max_value=50
)



# Education mapping

education_map = {

    "B.Sc":1,
    "B.Tech":2,
    "M.Sc":3,
    "M.Tech":4,
    "PhD":5

}


education = st.selectbox(
    "Select Education",
    list(education_map.keys())
)



# Skill mapping

skill_map = {

    "Python":1,
    "Java":1,
    "SQL":1,

    "Data Analysis":2,
    "Machine Learning":3,

    "Deep Learning":4,
    "AI Research":5

}


skill = st.selectbox(
    "Select Skill Level",
    list(skill_map.keys())
)



if st.button("Predict Salary"):


    education_value = education_map[education]


    skill_value = skill_map[skill]


    input_data = np.array(
        [[
            experience,
            education_value,
            skill_value
        ]]
    )


    prediction = model.predict(
        input_data
    )


    st.success(
        f"Expected Salary: ₹{prediction[0]:,.2f}"
    )