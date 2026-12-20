import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Travel Lead Assessment", page_icon="🧳")
st.title("Travel Lead Assessment")
st.caption("Enter information already known about the lead.")
@st.cache_resource
def trained_ensemble():
    return joblib.load(Path(__file__).parent / "model.joblib")

with st.form(key="assessment"):
    st.subheader("Customer profile")
    a, b = st.columns(2)
    profile = {
        "Age": a.number_input("Customer age", 18, 100, 37),
        "CityTier": b.selectbox("City category", (1, 2, 3)),
        "Occupation": a.radio("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"]),
        "Designation": b.selectbox("Work designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"]),
        "MonthlyIncome": a.number_input("Monthly income", min_value=0, value=23000),
        "MaritalStatus": b.selectbox("Marital status", ["Single", "Married", "Divorced", "Unmarried"])
    }
    st.subheader("Travel history and preferences")
    profile.update({
        "NumberOfPersonVisiting": a.number_input("Number visiting", 1, 12, 3),
        "NumberOfChildrenVisiting": b.number_input("Young children", 0, 3, 1),
        "NumberOfTrips": a.number_input("Annual trip count", 0, 50, 3),
        "PreferredPropertyStar": b.selectbox("Preferred property stars", [3, 4, 5]),
        "Passport": int(a.checkbox("Valid passport")),
        "OwnCar": int(b.checkbox("Car owned"))
    })
    calculate = st.form_submit_button("Calculate")
if calculate:
    if profile["NumberOfChildrenVisiting"] > profile["NumberOfPersonVisiting"]:
        st.warning("Check the number of children.")
    else:
        input_table = pd.DataFrame.from_records([profile])
        bundle = trained_ensemble()
        propensity = bundle.predict_proba(input_table)[0, 1]
        st.metric("Estimated purchase score", f"{propensity:.1%}")
        st.write("Priority for review" if propensity >= 0.5 else "Standard review")
        st.caption("A score supports campaign prioritisation; it does not establish eligibility.")
