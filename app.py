import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.title("🎓 Student Dropout Risk Predictor")
st.write(
    "An intelligent system that predicts student dropout risk "
    "using academic performance, attendance, and student background data."
)

st.info(
    "This application provides predictions to support student "
    "monitoring. It should not be used as the sole basis for decisions."
)


@st.cache_resource
def load_model():
    model=joblib.load("dropout_model.pkl")
    scaler=joblib.load("dropout_scaler.pkl")
    encoder=joblib.load("dropout_income_encoder.pkl")
    columns=joblib.load("dropout_columns.pkl")
    return  model,scaler,encoder,columns
model,scaler,encoder,columns=load_model()


st.header("Student Information")

with st.form("student_input_form"):

    st.subheader("1. Student Background")

    col1, col2 = st.columns(2)

    with col1:
        first_generation = st.selectbox(
            "First Generation Student",
            ["No", "Yes"]
        )

        disability_status = st.selectbox(
            "Disability Status",
            ["No", "Yes"]
        )

        family_income_level = st.selectbox(
            "Family Income Level",
            ["High", "Low", "Middle"]
        )

        scholarship_holder = st.selectbox(
            "Scholarship Holder",
            ["No", "Yes"]
        )

        tuition_up_to_date = st.selectbox(
            "Tuition Up to Date",
            ["No", "Yes"]
        )

    with col2:
        extracurricular_activities = st.selectbox(
            "Extracurricular Activities",
            ["No", "Yes"]
        )

        weekly_work_hours = st.number_input(
            "Weekly Work Hours",
            min_value=0,
            max_value=168,
            value=0
        )

        admission_grade = st.number_input(
            "Admission Grade",
            min_value=0.0,
            max_value=200.0,
            value=100.0
        )

    st.divider()

    st.subheader("2. Academic Performance and Behaviour")

    col3, col4 = st.columns(2)

    with col3:
        units_passed = st.number_input(
            "Units Passed",
            min_value=0,
            value=5
        )

        units_failed = st.number_input(
            "Units Failed",
            min_value=0,
            value=0
        )

        gpa_semester_1 = st.number_input(
            "GPA Semester 1",
            min_value=0.0,
            max_value=4.0,
            value=2.5
        )

        attendance_rate = st.number_input(
            "Attendance Rate (%)",
            min_value=0.0,
            max_value=100.0,
            value=75.0
        )

        assignments_submitted_rate = st.number_input(
            "Assignments Submitted Rate (%)",
            min_value=0.0,
            max_value=100.0,
            value=75.0
        )

        library_visits_per_month = st.number_input(
            "Library Visits Per Month",
            min_value=0,
            value=5
        )

    with col4:
        lms_logins_per_week = st.number_input(
            "LMS Logins Per Week",
            min_value=0.0,
            value=10.0
        )

        missed_deadlines = st.number_input(
            "Missed Deadlines",
            min_value=0,
            value=0
        )

        stress_level = st.slider(
            "Stress Level",
            min_value=1,
            max_value=10,
            value=5
        )

        satisfaction_score = st.slider(
            "Satisfaction Score",
            min_value=1,
            max_value=10,
            value=5
        )

        sleep_hours = st.number_input(
            "Sleep Hours",
            min_value=0.0,
            max_value=24.0,
            value=7.0
        )

    submitted = st.form_submit_button(
        "Submit Student Information",
        use_container_width=True
    )

    

    
if submitted:

    # Step 1: Create a DataFrame from the form inputs
    input_data = pd.DataFrame([{
        "first_generation": first_generation,
        "disability_status": disability_status,
        "family_income_level": family_income_level,
        "scholarship_holder": scholarship_holder,
        "tuition_up_to_date": tuition_up_to_date,
        "weekly_work_hours": weekly_work_hours,
        "admission_grade": admission_grade,
        "units_passed": units_passed,
        "units_failed": units_failed,
        "gpa_semester_1": gpa_semester_1,
        "attendance_rate": attendance_rate,
        "assignments_submitted_rate": assignments_submitted_rate,
        "library_visits_per_month": library_visits_per_month,
        "lms_logins_per_week": lms_logins_per_week,
        "extracurricular_activities": extracurricular_activities,
        "missed_deadlines": missed_deadlines,
        "stress_level": stress_level,
        "satisfaction_score": satisfaction_score,
        "sleep_hours": sleep_hours
    }])

    # Step 2: Convert Yes/No values into numbers
    binary_columns = [
        "first_generation",
        "disability_status",
        "scholarship_holder",
        "tuition_up_to_date",
        "extracurricular_activities"
    ]

    for col in binary_columns:
        input_data[col] = input_data[col].map({
            "No": 0,
            "Yes": 1
        })

    # Step 3: Apply Label Encoding to family income
    input_data["family_income_level"] = encoder.transform(
        input_data["family_income_level"]
    )

    # Step 4: Scale numerical columns
    numerical_columns = [
        "weekly_work_hours",
        "admission_grade",
        "units_passed",
        "units_failed",
        "gpa_semester_1",
        "attendance_rate",
        "assignments_submitted_rate",
        "library_visits_per_month",
        "lms_logins_per_week",
        "missed_deadlines",
        "stress_level",
        "satisfaction_score",
        "sleep_hours"
    ]

    input_data[numerical_columns] = scaler.transform(
        input_data[numerical_columns]
    )

    # Step 5: Arrange columns in the model's expected order
    input_data = input_data[columns]


    # Step 6: Make prediction
    prediction = model.predict(input_data)

    # Calculate prediction probability
    probability = model.predict_proba(input_data)

    risk_probability = probability[0][1] * 100

    # Step 7: Display prediction result
    st.divider()
    st.subheader("Student Dropout Risk Assessment")

    if prediction[0] == 1:

        st.metric(
            "Estimated Dropout Risk Probability",
            f"{risk_probability:.2f}%"
        )

        st.error("⚠️ High Dropout Risk")

        st.write(
            "The model identifies this student as potentially at risk "
            "of dropping out."
        )

        st.warning(
            "Consider reviewing the student's academic progress "
            "and providing appropriate support."
        )

    elif prediction[0] == 0:

        st.metric(
            "Estimated Dropout Risk Probability",
            f"{risk_probability:.2f}%"
        )

        st.success("✅ Low Dropout Risk")

        st.write(
            "The model does not identify this student as at risk "
            "of dropping out."
        )

        st.info(
            "Continue regular academic monitoring and student support."
        )

    else:
        st.warning("Unexpected prediction value.")



   

    

   



