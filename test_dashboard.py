"""Run with python -m unittest -v. Tests use the included classroom example."""
from pathlib import Path
import unittest
import pymupdf
import dashboard_v3_1 as app


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).with_name("Sensor_Study.pdf")
        cls.paper = app.read_paper(source.read_bytes(), source.name)

    def test_extraction(self):
        self.assertEqual(len(self.paper["pages"]), 3)
        self.assertGreater(self.paper["words"], 400)
        self.assertTrue(self.paper["terms"])
        self.assertFalse(self.paper["blank"])

    def test_summary_lengths_and_sources(self):
        for n in (3, 5, 8):
            with self.subTest(length=n):
                rows = app.summary_rows(self.paper, n)
                self.assertEqual(len(rows), n)
                for page, quote in rows:
                    self.assertIsNotNone(page)
                    self.assertIn(quote, app.clean(self.paper["pages"][page-1]))

    def test_repeated_evidence_has_no_unique_page(self):
        quote = "Our experiment shows that changing the threshold reduces missed faults."
        paper = {"pages": [quote, quote], "summaries": {}}
        self.assertEqual(app.summary_rows(paper, 3), [(None, quote)])

    def test_highlights_have_real_sources(self):
        expected = {"Research objective": 1, "Methodology": 2, "Results": 3, "Conclusion": 3}
        for name, number in expected.items():
            page, text = self.paper["highlights"][name]
            self.assertEqual(page, number)
            self.assertIn(text, app.clean(self.paper["pages"][page-1]))

    def test_pdf_and_text_report(self):
        for n in (3, 5, 8):
            rows = app.summary_rows(self.paper, n)
            text = app.text_report(self.paper, rows)
            with pymupdf.open(stream=app.pdf_report(self.paper, rows), filetype="pdf") as pdf:
                report = app.clean(" ".join(p.get_text() for p in pdf))
                self.assertIn("Research highlights", report)
                self.assertIn("Key terms", report)
                for _, quote in rows:
                    self.assertIn(quote, report)
                    self.assertIn(quote, text)

    def test_source_page_image(self):
        for page in (1, 2, 3):
            image = app.page_image(self.paper, page)
            self.assertTrue(image.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_search_is_literal_and_escaped(self):
        markup = app.page_text("<b>Score</b> 1.5 and 1x5", "1.5")
        self.assertIn("&lt;b&gt;", markup)
        self.assertIn("<mark>1.5</mark>", markup)
        self.assertEqual(markup.count("<mark>"), 1)

    def test_invalid_upload(self):
        for data in (b"", b"A text file"):
            with self.assertRaises(app.PaperError):
                app.read_paper(data, "sample.pdf")

    def test_blank_upload(self):
        with pymupdf.open() as doc:
            doc.new_page()
            with self.assertRaisesRegex(app.PaperError, "OCR"):
                app.read_paper(doc.tobytes(), "blank.pdf")

    def test_encrypted_upload(self):
        with pymupdf.open() as doc:
            doc.new_page()
            data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256,
                               user_pw="example", owner_pw="sample-owner")
            with self.assertRaisesRegex(app.PaperError, "password"):
                app.read_paper(data, "locked.pdf")


    def test_table_rows_do_not_win(self):
        pages = [
            "4 Results\n4.1 Weather Forecasting\n"
            "The improved forecast reached 94.5% accuracy on the test set.",
            "Table 3: Models and scores\n"
            "Example (2013) [7]    baseline       81.3\n"
            "Control (2014) [8]    supervised     83.6\n"
            "Method (2015) [9]     unsupervised   91.8\n\n"
            "increased the length of every sequence by 300."
        ]
        findings = app.analyze_source(pages)[1]
        self.assertEqual(findings["Results"], (1, pages[0].splitlines()[-1]))
        paper = {"pages": pages, "summaries": {}, "highlights": findings}
        self.assertNotIn("4.1 Weather Forecasting", str(app.summary_rows(paper, 3)))

    def test_flattened_citation_list_is_rejected(self):
        raw = ("Results\n(2012) [1] mixed 76.9 Sample (2013) [2] version 78.0 "
               "Other (2014) [3] mixed 85.7 increased training length to 50.")
        self.assertNotIn("Results", app.analyze_source([raw])[1])

    def test_inconclusive_outcome_is_preserved(self):
        message = "We found no significant difference between the three groups."
        self.assertEqual(app.analyze_source(["Results\n"+message])[1]["Results"], (1, message))

    def test_no_artificial_passage_from_table_gap(self):
        raw = ("Results\nThe classifier achieved\nExample 1    80.2\n"
               "Example 2    87.5\nvery high accuracy in every test.")
        self.assertNotIn("Results", app.analyze_source([raw])[1])

    def test_early_context_keeps_selected_evidence(self):
        early = (1, "We investigate the reliability of short term forecasts.")
        outcome = (5, "The forecast achieved a mean accuracy of 89%.")
        detail = (5, "The model used the same settings for each run.")
        end = (6, "The model has potential for local forecasting.")
        old = [outcome, detail, end]
        paper = {"highlights": {"Research objective": early, "Results": outcome, "Conclusion": end}}
        self.assertEqual(app.add_context(old, paper), [early, outcome, end])


if __name__ == "__main__":
    unittest.main()
