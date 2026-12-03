import streamlit as st

from predict import load_model, predict_sentiment


@st.cache_resource
def get_model():
    return load_model()


st.set_page_config(page_title="Complaint Sentiment Analyzer", page_icon="💬")

st.html("""
    <style>
        .stMainBlockContainer {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        .stMainBlockContainer h1 {
            text-align: center;
        }
    </style>
""")

st.title("Customer Sentiment Analyzer")
st.html(
    '<p style="text-align: center;">'
    "Enter a customer complaint to see whether its positive, neutral, or negative."
    "</p>"
)

with st.form("sentiment_form"):
    complaint = st.text_area(
        "Customer complaint",
        placeholder="For example: My order arrived late and I am disappointed.",
        max_chars=2000,
        height=150,
    )
    submitted = st.form_submit_button("Analyze sentiment", use_container_width=True)

if submitted:
    complaint = complaint.strip()
    if not complaint:
        st.error("Please enter a complaint before analyzing.")
    else:
        model, vectorizer = get_model()
        sentiment, confidence = predict_sentiment(complaint, model, vectorizer)
        st.subheader("Prediction")
        st.markdown(
            f"**Sentiment:** {str(sentiment).title()} &nbsp; | &nbsp; "
            f"**Model confidence:** {confidence:.1%}"
        )
        st.progress(float(confidence))
