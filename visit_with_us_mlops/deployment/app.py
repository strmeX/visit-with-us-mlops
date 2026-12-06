# === CELL 14: Streamlit web application ===
import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

MODEL_REPO = "strmeX/visit-with-us-wellness-model"
MODEL_FILE = "best_wellness_model.joblib"

st.set_page_config(
    page_title="Visit with Us - Wellness Package Predictor",
    page_icon="🌿",
    layout="wide"
)

@st.cache_resource
def load_model():
    """Download and cache the registered model pipeline from Hugging Face Hub."""
    model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
    return joblib.load(model_path)

model = load_model()

st.title("🌿 Visit with Us: Wellness Tourism Package Predictor")
st.markdown(
    "Predict whether a prospective customer will purchase the **Wellness Tourism Package** "
    "before initiating a targeted marketing campaign."
)

# Sidebar for customer demographics
st.sidebar.header("Customer Profile")
age = st.sidebar.slider("Age", min_value=18, max_value=80, value=35)
gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
marital_status = st.sidebar.selectbox("Marital Status", ["Single", "Married", "Divorced", "Unmarried"])
city_tier = st.sidebar.selectbox("City Tier", [1, 2, 3])
occupation = st.sidebar.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
designation = st.sidebar.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
monthly_income = st.sidebar.number_input("Monthly Income", min_value=1000, max_value=200000, value=22000, step=500)

# Main panel for travel preferences & sales pitch interaction
col1, col2 = st.columns(2)

with col1:
    st.subheader("Travel & Lifestyle")
    num_persons = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=3)
    num_children = st.number_input("Children Visiting (Under Age 5)", min_value=0, max_value=5, value=0)
    pref_star = st.selectbox("Preferred Hotel Star Rating", [3.0, 4.0, 5.0])
    num_trips = st.number_input("Average Annual Trips", min_value=0, max_value=25, value=3)
    passport = st.radio("Holds Valid Passport?", ["Yes", "No"], horizontal=True)
    own_car = st.radio("Owns a Car?", ["Yes", "No"], horizontal=True)

with col2:
    st.subheader("Sales Pitch Interaction")
    typeof_contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
    product_pitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    pitch_score = st.slider("Pitch Satisfaction Score", min_value=1, max_value=5, value=3)
    num_followups = st.number_input("Number of Follow-ups", min_value=0, max_value=10, value=3)
    pitch_duration = st.number_input("Duration of Pitch (minutes)", min_value=1, max_value=130, value=15)

# Engineer the same IncomePerPerson feature used during training
income_per_person = monthly_income / max(num_persons, 1)

input_data = pd.DataFrame([{
    "Age": age,
    "TypeofContact": typeof_contact,
    "CityTier": city_tier,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": num_persons,
    "PreferredPropertyStar": pref_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": num_trips,
    "Passport": 1 if passport == "Yes" else 0,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": num_children,
    "Designation": designation,
    "MonthlyIncome": monthly_income,
    "PitchSatisfactionScore": pitch_score,
    "ProductPitched": product_pitched,
    "NumberOfFollowups": num_followups,
    "DurationOfPitch": pitch_duration,
    "IncomePerPerson": income_per_person,
}])

st.divider()
if st.button("Predict Purchase Likelihood", type="primary"):
    proba = float(model.predict_proba(input_data)[:, 1][0])
    prediction = int(model.predict(input_data)[0])

    st.metric(label="Estimated Purchase Probability", value=f"{proba:.1%}")
    if prediction == 1:
        st.success("High Likelihood: Prioritize this customer for the Wellness Tourism Package.")
    else:
        st.info("Low Likelihood: Deprioritize or nurture with a different offer.")
