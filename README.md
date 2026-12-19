# PaperLens

PaperLens helps readers check a research finding against its original PDF page. It runs locally in a browser and uses extractive natural language processing to select passages from an English paper. No cloud AI account or API key is required.

![PaperLens showing four research highlights with links to the original pages of a synthetic sensor study](preview.png)

## Try the sample

Choose **Try the example paper** on the home screen. The included three-page sensor study uses fictional data.

1. In **Summary**, choose 3, 5 or 8 sentences. Look at which terms occur in the most sentences.
2. In **Highlights**, find **Results** and select **Open page 3**.
3. In **Source**, search for `98.6%`. The example reports high accuracy but only 40% recall. The original page explains why those scores can occur together.
4. In **Export**, download the full analysis as PDF or plain text, or save just the summary.

The numbers in this example describe the fictional sensor experiment. They do not measure PaperLens summary quality.

## Run locally on Windows

The project uses Python 3.14 on Windows. After cloning the repository or extracting the downloaded ZIP, open Command Prompt in the directory that contains `dashboard_v3_1.py`.

Create an environment and install the dependencies once.

```cmd
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
```

Start PaperLens from the same directory.

```cmd
.venv\Scripts\python.exe -m streamlit run dashboard_v3_1.py --server.address 127.0.0.1 --server.port 8507
```

Open [the local dashboard](http://127.0.0.1:8507) on that computer. Keep the terminal open while using the app. Press **Ctrl+C** to stop it.

## How it works

| Module | Role |
| --- | --- |
| `dashboard_v3_1.py` | Uses Streamlit and PyMuPDF to read the layout, keep page references, display the original PDF and export reports. |
| `summarizer.py` | Uses TF-IDF and cosine similarity to build a sentence graph. TextRank scores the sentences. The selector reduces repetition and restores reading order. |
| `paper_analysis.py` | Uses headings and language patterns to identify research highlights and extract key terms. |

Read about the graph ranking method in [Mihalcea and Tarau, TextRank (2004)](https://aclanthology.org/W04-3252/).

## Input and limitations

Use one English PDF with selectable text at a time. The limits are 30 MB, 150 pages and 550,000 extracted characters. Image-only scans need OCR before upload. Tables, equations and multiple columns can cause missing or merged passages. Check the original page before citing a result.

## Tests

```cmd
.venv\Scripts\python.exe -m unittest -v test_dashboard
```

In a separate Python 3.12.16 test environment, 14 of 15 checks passed for version 3.1. The remaining check, `test_repeated_evidence_has_no_unique_page`, expects an ambiguous page reference when identical text appears on two pages. This version returns the first matching page.
