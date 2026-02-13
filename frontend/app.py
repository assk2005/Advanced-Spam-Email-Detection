import streamlit as st
import requests

st.set_page_config(page_title="Advanced Spam Detector",layout="centered")

st.markdown("""
<style>
.main {
    background-color:#0E1117;
    color:white;
}
.stTextArea textarea {
    background-color:#1E1E1E;
    color:white;
}
.stButton>button {
    background-color:#4CAF50;
    color:white;
    font-weight:bold;
}
</style>
""",unsafe_allow_html=True)

st.title("📧 Advanced Spam Email Detection")
st.caption("AI-powered email security system")

email_text=st.text_area("Paste Email Content Below",height=250)

if st.button("Analyze Email"):
    if email_text.strip()=="":
        st.warning("Please enter email content.")
    else:
        response=requests.post(
            "http://127.0.0.1:8000/predict",
            json={"text":email_text}
        )

        result=response.json()

        probability=result["probability"]
        prediction=result["prediction"]
        risk=result["risk_level"]
        features=result["feature_analysis"]

        st.divider()
        st.subheader("Detection Result")

        if prediction=="Spam":
            st.error(f"🚨 {prediction}")
        else:
            st.success(f"✅ {prediction}")

        st.progress(probability)
        st.metric("Spam Probability",f"{probability*100:.2f}%")

        if risk=="High":
            st.error("Risk Level: HIGH")
        elif risk=="Medium":
            st.warning("Risk Level: MEDIUM")
        else:
            st.success("Risk Level: LOW")

        st.divider()
        st.subheader("Feature Analysis")

        col1,col2=st.columns(2)

        col1.metric("Links Found",features["link_count"])
        col1.metric("Exclamation Marks",features["exclamation_count"])
        col1.metric("Suspicious Words",features["suspicious_word_count"])

        col2.metric("Uppercase Ratio",features["uppercase_ratio"])
        col2.metric("Digit Ratio",features["digit_ratio"])
        col2.metric("Email Length",features["email_length"])

st.divider()
st.caption("Built with FastAPI + RandomForest + TF-IDF + Streamlit")
