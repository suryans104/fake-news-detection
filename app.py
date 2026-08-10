import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Page title
st.title("Fake News Detection")

# Input
news = st.text_area("Enter News Article")

# Button
if st.button("Check News"):
    if news.strip():
        # Convert text into numerical features
        news_vector = vectorizer.transform([news])

        # Prediction
        prediction = model.predict(news_vector)[0]

        if prediction == 0:
            st.error("FAKE NEWS ❌")
        else:
            st.success("REAL NEWS ✅")
    else:
        st.warning("Please enter a news article.")

st.info("""
⚠️ Disclaimer:
This model is trained on a specific dataset of fake and real news articles.
Its predictions are based on patterns learned from the training data and
may not be accurate for every type of news.
""")