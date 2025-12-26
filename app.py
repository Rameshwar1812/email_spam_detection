import streamlit as st
import joblib
import os

MODEL_PATH = "spam_model.joblib"

st.set_page_config(page_title="Email Spam Detector", page_icon="📧")

st.title("📧 Email Spam Detection")
st.write("Enter an email message below to check whether it is **Spam** or **Ham**.")

# Check if model exists
if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Please run `python main.py` first.")
    st.stop()

# Load model
model = joblib.load(MODEL_PATH)

# Text input
email_text = st.text_area(
    "Email Content",
    height=250,
    placeholder="Paste the email content here..."
)

# Predict button
if st.button("Check Spam"):
    if email_text.strip() == "":
        st.warning("Please enter some email text.")
    else:
        prediction = model.predict([email_text])[0]

        if prediction == "spam":
            st.error("🚨 This email is classified as **SPAM**")
        else:
            st.success("✅ This email is classified as **HAM (Not Spam)**")
