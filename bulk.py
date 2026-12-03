import csv
import io

import pandas as pd

from predict import predict_sentiments


MAX_ROWS = 1000
MAX_COMPLAINT_LENGTH = 2000
MAX_FILE_BYTES = 5 * 1024 * 1024
RESULT_COLUMNS = ("predicted_sentiment", "model_confidence", "analysis_status")
CSV_TEMPLATE = (
    "complaint_id,complaint\n"
    '1,"My order arrived late, and I am disappointed."\n'
    '2,"Thank you for resolving my issue quickly."\n'
    '3,"Please check the status of my refund."\n'
)


def read_complaints_csv(content: bytes) -> pd.DataFrame:
    if len(content) > MAX_FILE_BYTES:
        raise ValueError("The CSV must be 5 MB or smaller.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Save the file as CSV UTF-8 and upload it again.") from exc

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        header = next(reader, [])
        if not header or any(not name.strip() for name in header):
            raise ValueError("The CSV must have a header with non-empty column names.")
        if len(set(header)) != len(header):
            raise ValueError("The CSV must not contain duplicate column names.")
        if "complaint" not in header:
            raise ValueError("The CSV must contain a column named complaint (lowercase).")
        if any(name in RESULT_COLUMNS for name in header):
            raise ValueError(
                "Remove or rename these reserved output columns before uploading: "
                + ", ".join(RESULT_COLUMNS)
            )

        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(
                    f"CSV line {reader.line_num} has a different number of fields "
                    "than the header. Put text containing commas inside double quotes."
                )
            rows.append(row)
            if len(rows) > MAX_ROWS:
                raise ValueError(f"Upload no more than {MAX_ROWS:,} complaint rows at a time.")
    except csv.Error as exc:
        raise ValueError(
            "The CSV has invalid quoting or formatting. Export it again as CSV UTF-8."
        ) from exc

    if not rows:
        raise ValueError("The CSV contains no complaint rows. Add at least one row.")
    return pd.DataFrame(rows, columns=header)


def analyze_complaints(complaints: pd.DataFrame, model, vectorizer) -> pd.DataFrame:
    results = complaints.copy()
    text = complaints["complaint"].str.strip()
    blank = text.eq("")
    too_long = text.str.len().gt(MAX_COMPLAINT_LENGTH)
    valid = ~blank & ~too_long

    for column in RESULT_COLUMNS:
        results[column] = ""
    results.loc[blank, "analysis_status"] = "Skipped: blank complaint"
    results.loc[too_long, "analysis_status"] = (
        f"Skipped: exceeds {MAX_COMPLAINT_LENGTH:,} characters"
    )
    if valid.any():
        sentiments, confidences = predict_sentiments(text[valid].tolist(), model, vectorizer)
        results.loc[valid, "predicted_sentiment"] = [
            str(sentiment).title() for sentiment in sentiments
        ]
        results.loc[valid, "model_confidence"] = [
            f"{confidence:.1%}" for confidence in confidences
        ]
        results.loc[valid, "analysis_status"] = "Analyzed"
    return results
