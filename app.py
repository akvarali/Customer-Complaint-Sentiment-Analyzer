import streamlit as st

from bulk import CSV_TEMPLATE, analyze_complaints, read_complaints_csv
from predict import load_model, predict_sentiment


@st.cache_resource # Cache the loaded model and vectorizer to avoid reloading them on every interaction, improving performance.
def get_model(): # Load and return the trained sentiment model and TF-IDF vectorizer.
    return load_model()


def clear_bulk_results(): # Clear the bulk analysis results from the session state to reset the interface.
    st.session_state.pop("bulk_results", None)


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

single_tab, bulk_tab = st.tabs(["Single complaint", "Bulk CSV analysis"])

with single_tab:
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

with bulk_tab:
    with st.expander("CSV format, Do's and Don'ts", expanded=True):
        st.markdown(
            "Use a **CSV UTF-8**, comma-separated file with a lowercase "
            "**`complaint`** column. Extra columns, such as an ID, are preserved."
        )
        st.code(CSV_TEMPLATE, language="csv")
        st.download_button(
            "Download sample CSV",
            data=CSV_TEMPLATE,
            file_name="complaints_template.csv",
            mime="text/csv",
            on_click="ignore",
        )
        st.markdown(
            "**Do**\n"
            "- Put one English complaint in each row, with a header in the first row.\n"
            "- Upload at most **1,000 complaint rows** and **5 MB** per file.\n"
            "- Keep each complaint within **2,000 characters**.\n"
            "- Quote text containing commas, line breaks, or double quotes. "
            'Escape a double quote by doubling it (`""`); spreadsheet CSV export does this for you.\n'
            "- Remove unnecessary personal or confidential information before uploading.\n\n"
            "**Don't**\n"
            "- Upload Excel workbooks, PDFs, or files merely renamed to `.csv`.\n"
            "- Rename the required header (for example, `Complaint` is not `complaint`).\n"
            "- Use empty or duplicate column names, or the reserved output columns "
            "`predicted_sentiment`, `model_confidence`, and `analysis_status`.\n"
            "- Expect predictions for blank or overlong complaints: these rows are "
            "marked **Skipped**, with the reason. Empty file lines are ignored.\n"
            "- Treat model confidence as a guarantee of correctness."
        )

    uploaded_file = st.file_uploader(
        "Upload complaints CSV",
        type=["csv"],
        max_upload_size=5,
        key="bulk_upload",
        on_change=clear_bulk_results,
    )
    complaints = None
    if uploaded_file is not None:
        try:
            complaints = read_complaints_csv(uploaded_file.getvalue())
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.caption(f"{len(complaints):,} rows uploaded. Preview of the first 5 rows:")
            st.dataframe(complaints.head(5), hide_index=True)

    if st.button("Analyze CSV", disabled=complaints is None):
        if complaints is not None:
            with st.spinner("Analyzing complaints..."):
                model, vectorizer = get_model()
                st.session_state["bulk_results"] = analyze_complaints(
                    complaints, model, vectorizer
                )

    if "bulk_results" in st.session_state and complaints is not None:
        results = st.session_state["bulk_results"]
        analyzed = results["analysis_status"].eq("Analyzed").sum()
        skipped = len(results) - analyzed
        st.subheader("Bulk results")
        st.write(f"Total: {len(results):,} | Analyzed: {analyzed:,} | Skipped: {skipped:,}")
        counts = results["predicted_sentiment"].value_counts()
        st.write(
            f"Positive: {counts.get('Positive', 0):,} | "
            f"Neutral: {counts.get('Neutral', 0):,} | "
            f"Negative: {counts.get('Negative', 0):,}"
        )
        if skipped:
            st.warning("Some rows were skipped. See analysis_status for the reason.")
        st.dataframe(results, hide_index=True)
        st.download_button(
            "Download results CSV",
            data=results.to_csv(index=False).encode("utf-8-sig"),
            file_name="complaint_sentiment_results.csv",
            mime="text/csv",
            on_click="ignore",
        )
