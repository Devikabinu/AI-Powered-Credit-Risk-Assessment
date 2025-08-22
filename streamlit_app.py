import streamlit as st
import requests
import pandas as pd
from pathlib import Path

# Set page config
st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="🏦",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {color: #1E3A8A;}
    .stButton>button {
        background-color: #1E3A8A;
        color: white;
        font-weight: bold;
        border-radius: 5px;
        padding: 0.5rem 1rem;
    }
    .stButton>button:hover {
        background-color: #1E40AF;
        color: white;
    }
    .result-box {
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        color: #1F2937;  
    }
    .approved {
        background-color: #D1FAE5; 
        border-left: 5px solid #10B981;
    }
    .rejected {
        background-color: #FEE2E2; 
        border-left: 5px solid #EF4444;
    }
    .result-box h3 {
        color: #111827;  
        margin-top: 0;
    }
    .result-box p {
        margin: 0.5rem 0;
        color: #1F2937;  
    }
</style>
""", unsafe_allow_html=True)

# API endpoint
API_URL = "http://127.0.0.1:8000/predict"

# Function to make prediction
@st.cache_data(show_spinner=False)
def predict_loan_risk(application_data):
    try:
        response = requests.post(API_URL, json=application_data)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error connecting to the API: {e}")
        return None

def main():
    st.title("🏦 AI-Powered Credit Risk Assessment")
    st.markdown("### Make smarter lending decisions with machine learning")
    
    # Create form
    with st.form("loan_application"):
        st.markdown("### Applicant Information")
        col1, col2 = st.columns(2)
        
        with col1:
            person_age = st.number_input(
                "Applicant Age",
                min_value=18,
                max_value=100,
                value=30,
                step=1,
                help="Age of the applicant"
            )
            
            person_income = st.number_input(
                "Annual Income ($)",
                min_value=0,
                value=60000,
                step=1000,
                help="Gross annual income of the applicant"
            )
            
            person_home_ownership = st.selectbox(
                "Home Ownership",
                ["RENT", "MORTGAGE", "OWN", "OTHER"],
                help="Applicant's housing status"
            )
            
            person_emp_length = st.number_input(
                "Employment Length (years)",
                min_value=0.0,
                max_value=100.0,
                value=5.0,
                step=0.5,
                format="%.1f",
                help="Years of employment"
            )
            
        with col2:
            loan_intent = st.selectbox(
                "Loan Purpose",
                ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"],
                help="Purpose of the loan"
            )
            
            loan_grade = st.selectbox(
                "Loan Grade",
                ["A", "B", "C", "D", "E", "F", "G"],
                help="Loan grade assigned by the bank"
            )
            
            loan_amnt = st.number_input(
                "Loan Amount ($)",
                min_value=1000,
                max_value=100000,
                value=10000,
                step=500,
                help="Amount requested for the loan"
            )
            
            loan_percent_income = st.slider(
                "Loan to Income Ratio",
                min_value=0.0,
                max_value=1.0,
                value=0.2,
                step=0.01,
                format="%.2f",
                help="Loan amount divided by annual income"
            )
        
        st.markdown("### Credit History")
        col3, col4 = st.columns(2)
        
        with col3:
            cb_person_default_on_file = st.selectbox(
                "Previous Default",
                ["Y", "N"],
                format_func=lambda x: "Yes" if x == "Y" else "No",
                help="Whether the person has defaulted in the past"
            )
            
        with col4:
            cb_person_cred_hist_length = st.number_input(
                "Credit History Length (months)",
                min_value=0,
                max_value=1200,
                value=60,
                step=1,
                help="Length of credit history in months"
            )
        
        # Submit button
        submitted = st.form_submit_button("Assess Credit Risk")
        
        if submitted:
            # Prepare application data
            application_data = {
                "person_age": int(person_age),
                "person_income": float(person_income),
                "person_home_ownership": person_home_ownership,
                "person_emp_length": float(person_emp_length),
                "loan_intent": loan_intent,
                "loan_grade": loan_grade,
                "loan_amnt": float(loan_amnt),
                "loan_percent_income": float(loan_percent_income),
                "cb_person_default_on_file": cb_person_default_on_file,
                "cb_person_cred_hist_length": int(cb_person_cred_hist_length)
            }
            
            # Show loading spinner
            with st.spinner("Analyzing credit risk..."):
                # Make API call
                result = predict_loan_risk(application_data)
                
                if result:
                    # Display results
                    st.markdown("## 📊 Risk Assessment Results")
                    
                    # Determine result box class
                    result_class = "approved" if result["approved"] else "rejected"
                    status_text = "Approved" if result["approved"] else "Rejected"
                    
                    # Display result box
                    st.markdown(
                        f"""
                        <div class="result-box {result_class}">
                            <h3>Decision: {status_text}</h3>
                            <p><strong>Risk Level:</strong> {result['risk_level']}</p>
                            <p><strong>Probability of Default:</strong> {result['probability_default']*100:.1f}%</p>
                            <p><strong>Recommended Interest Rate:</strong> {result['interest_rate']:.2f}%</p>
                            <p><strong>Reason:</strong> {result['decision_reason']}</p>
                        </div>
                        """, 
                        unsafe_allow_html=True
                    )
                    
                    # Show explanation
                    if result["approved"]:
                        st.success("✅ This application has been approved based on the risk assessment.")
                        st.info(f"💡 The recommended interest rate of {result['interest_rate']:.2f}% reflects the applicant's risk profile.")
                    else:
                        st.error("❌ This application has been rejected due to high risk of default.")
                        st.warning("⚠️ Consider requesting additional documentation or a co-signer if you wish to proceed with this application.")
                    
                    # Show risk factors
                    st.markdown("### Key Risk Factors")
                    risk_factors = []
                    
                    if result["probability_default"] > 0.5:
                        risk_factors.append(f"High probability of default ({result['probability_default']*100:.1f}%)")
                    if person_age < 21 or person_age > 70:
                        risk_factors.append("Applicant age may affect repayment ability")
                    if loan_percent_income > 0.5:
                        risk_factors.append("High loan to income ratio")
                    if cb_person_default_on_file == "Y":
                        risk_factors.append("Previous default on record")
                    if person_emp_length < 1:
                        risk_factors.append("Limited employment history")
                    
                    if risk_factors:
                        for factor in risk_factors:
                            st.markdown(f"- {factor}")
                    else:
                        st.info("No significant risk factors identified.")

if __name__ == "__main__":
    main()
