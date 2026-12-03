import io
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from bulk import (
    CSV_TEMPLATE,
    MAX_FILE_BYTES,
    MAX_ROWS,
    RESULT_COLUMNS,
    analyze_complaints,
    read_complaints_csv,
)
from predict import load_model, predict_sentiment


class BulkCsvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.vectorizer = load_model()

    def test_template_and_utf8_bom_preserve_extra_columns_and_quoted_text(self):
        frame = read_complaints_csv(CSV_TEMPLATE.encode("utf-8-sig"))
        self.assertEqual(frame["complaint_id"].tolist(), ["1", "2", "3"])
        self.assertIn(",", frame.loc[0, "complaint"])
        quoted = read_complaints_csv(
            'id,complaint\n001,"Said ""hello"",\nthen left."\n002,NA\n'.encode()
        )
        self.assertEqual(quoted.loc[0, "id"], "001")
        self.assertEqual(quoted.loc[0, "complaint"], 'Said "hello",\nthen left.')
        self.assertEqual(quoted.loc[1, "complaint"], "NA")

    def test_invalid_uploads_have_actionable_errors(self):
        cases = [
            (b"", "header"),
            (b"complaint\n", "no complaint rows"),
            (b"Complaint\nhello\n", "lowercase"),
            (b"id,complaint,complaint\n1,a,b\n", "duplicate"),
            (b",complaint\n1,a\n", "non-empty"),
            (b"complaint,analysis_status\na,done\n", "reserved"),
            (b"complaint\nhello,there\n", "different number"),
            (b"id,complaint\n1\n", "different number"),
            (b'complaint\n"unterminated', "quoting"),
            (b"complaint\n\xff\n", "UTF-8"),
            (b"x" * (MAX_FILE_BYTES + 1), "5 MB"),
        ]
        for content, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    read_complaints_csv(content)

    def test_row_limit_accepts_1000_and_rejects_1001(self):
        content = b"complaint\n" + b"Please check my order\n" * MAX_ROWS
        frame = read_complaints_csv(content)
        self.assertEqual(len(frame), 1000)
        results = analyze_complaints(frame, self.model, self.vectorizer)
        self.assertEqual(len(results), 1000)
        self.assertTrue(results["analysis_status"].eq("Analyzed").all())
        with self.assertRaisesRegex(ValueError, "1,000"):
            read_complaints_csv(content + b"Another complaint\n")

    def test_batch_matches_real_model_and_preserves_input(self):
        original = read_complaints_csv(CSV_TEMPLATE.encode())
        results = analyze_complaints(original, self.model, self.vectorizer)
        pd.testing.assert_frame_equal(results[original.columns], original)
        self.assertEqual(list(results.columns[-3:]), list(RESULT_COLUMNS))
        self.assertNotIn("analysis_status", original.columns)
        probabilities = self.model.predict_proba(
            self.vectorizer.transform(original["complaint"])
        )
        predictions = self.model.classes_[probabilities.argmax(axis=1)]
        for index, row in results.iterrows():
            self.assertEqual(row["predicted_sentiment"], str(predictions[index]).title())
            self.assertEqual(row["model_confidence"], f"{probabilities[index].max():.1%}")
            self.assertEqual(row["analysis_status"], "Analyzed")
            sentiment, confidence = predict_sentiment(
                row["complaint"], self.model, self.vectorizer
            )
            self.assertEqual(str(sentiment).title(), row["predicted_sentiment"])
            self.assertEqual(f"{confidence:.1%}", row["model_confidence"])
        downloaded = results.to_csv(index=False).encode("utf-8-sig")
        restored = pd.read_csv(io.BytesIO(downloaded), dtype=str, keep_default_na=False)
        pd.testing.assert_frame_equal(restored, results)

    def test_invalid_rows_are_skipped_and_2000_character_boundary_is_valid(self):
        frame = pd.DataFrame(
            {"complaint": ["", " \t ", "a" * 2001, "a" * 2000, "  Great service  "]}
        )
        results = analyze_complaints(frame, self.model, self.vectorizer)
        self.assertEqual(
            results["analysis_status"].tolist(),
            [
                "Skipped: blank complaint",
                "Skipped: blank complaint",
                "Skipped: exceeds 2,000 characters",
                "Analyzed",
                "Analyzed",
            ],
        )
        self.assertTrue(results.loc[:2, "model_confidence"].eq("").all())
        self.assertTrue(results.loc[:2, "predicted_sentiment"].eq("").all())
        self.assertEqual(results.loc[4, "complaint"], "  Great service  ")

    def test_all_skipped_rows_do_not_call_prediction(self):
        results = analyze_complaints(pd.DataFrame({"complaint": ["", " "]}), None, None)
        self.assertTrue(results["analysis_status"].str.startswith("Skipped:").all())


class StreamlitCsvTests(unittest.TestCase):
    def setUp(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        self.app = AppTest.from_file(str(app_path), default_timeout=30).run()
        self.assertFalse(self.app.exception)

    def analyze_button(self):
        return next(button for button in self.app.button if button.label == "Analyze CSV")

    def upload(self, content):
        self.app.get("file_uploader")[0].set_value(
            ("complaints.csv", content, "text/csv")
        ).run()
        self.assertFalse(self.app.exception)

    def test_single_complaint_validation_and_prediction_still_work(self):
        self.app.button[0].click().run()
        self.assertEqual(
            self.app.error[0].value, "Please enter a complaint before analyzing."
        )
        self.app.text_area[0].set_value("card not delivered")
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.subheader[0].value, "Prediction")
        self.assertTrue(
            any("**Sentiment:** Neutral" in row.value for row in self.app.markdown)
        )

    def test_upload_analyze_rerun_download_and_clear_stale_results(self):
        self.assertTrue(self.analyze_button().disabled)
        self.upload(b'id,complaint\n001,Great service\n002," "\n')
        self.assertFalse(self.analyze_button().disabled)
        self.analyze_button().click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.dataframe[-1].value), 2)
        self.assertEqual(self.app.dataframe[-1].value.loc[0, "id"], "001")
        self.assertEqual(
            self.app.dataframe[-1].value.loc[1, "analysis_status"],
            "Skipped: blank complaint",
        )
        self.assertTrue(self.app.warning)
        self.assertTrue(
            any(
                button.label == "Download results CSV"
                for button in self.app.get("download_button")
            )
        )
        self.app.run()
        self.assertTrue(any(item.value == "Bulk results" for item in self.app.subheader))
        self.upload(b"wrong_header\nSome text\n")
        self.assertTrue(self.app.error)
        self.assertTrue(self.analyze_button().disabled)
        self.assertFalse(any(item.value == "Bulk results" for item in self.app.subheader))
        self.upload(CSV_TEMPLATE.encode())
        self.assertFalse(self.app.subheader)
        self.analyze_button().click().run()
        self.assertFalse(self.app.exception)
        self.app.get("file_uploader")[0].set_value(None).run()
        self.assertFalse(self.app.subheader)
        self.assertTrue(self.analyze_button().disabled)


if __name__ == "__main__":
    unittest.main()
