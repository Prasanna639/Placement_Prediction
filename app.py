
import streamlit as st
import pandas as pd
import joblib

# Load trained model
saved_model = joblib.load("models/placement_model.pkl")

model = saved_model["model"]

st.set_page_config(
    page_title="Student Placement Prediction",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Placement Prediction")

st.write(
    "Predict student placement status using "
    "academic performance and student activities."
)

st.info(
    "This model is trained on a public educational "
    "dataset. Predictions are estimates, not guarantees."
)

with st.form("placement_form"):

    st.subheader("Academic Details")

    cgpa = st.slider(
        "CGPA",
        0.0, 10.0, 7.5, 0.1
    )

    ssc_marks = st.slider(
        "SSC Marks (%)",
        0.0, 100.0, 75.0
    )

    hsc_marks = st.slider(
        "HSC Marks (%)",
        0.0, 100.0, 75.0
    )

    st.subheader("Skills and Experience")

    internships = st.number_input(
        "Number of Internships",
        min_value=0,
        max_value=10,
        value=1
    )

    projects = st.number_input(
        "Number of Projects",
        min_value=0,
        max_value=20,
        value=2
    )

    workshops = st.number_input(
        "Workshops / Certifications",
        min_value=0,
        max_value=20,
        value=1
    )

    aptitude_score = st.slider(
        "Aptitude Test Score",
        0.0, 100.0, 70.0
    )

    soft_skills = st.slider(
        "Soft Skills Rating",
        1.0, 5.0, 3.5, 0.1
    )

    extracurricular = st.selectbox(
        "Extracurricular Activities",
        ["Yes", "No"]
    )

    placement_training = st.selectbox(
        "Placement Training",
        ["Yes", "No"]
    )

    submitted = st.form_submit_button(
        "Predict Placement"
    )

if submitted:

    student = pd.DataFrame([{
        "CGPA": cgpa,
        "Internships": internships,
        "Projects": projects,
        "Workshops/Certifications": workshops,
        "AptitudeTestScore": aptitude_score,
        "SoftSkillsRating": soft_skills,
        "ExtracurricularActivities": extracurricular,
        "PlacementTraining": placement_training,
        "SSC_Marks": ssc_marks,
        "HSC_Marks": hsc_marks
    }])

    prediction = model.predict(student)[0]

    probabilities = model.predict_proba(student)[0]

    # Find probability for class 1
    placed_index = list(model.classes_).index(1)

    probability = probabilities[placed_index]

    st.subheader("Prediction Result")

    st.metric(
        "Estimated Placement Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    if prediction == 1:
        st.success("Prediction: Placed")
    else:
        st.warning("Prediction: Not Placed")

    st.caption(
        "This is a statistical estimate based on the "
        "training dataset. It does not guarantee employment."
    )
