# Final Project: Personal UPI Usage and Financial Analyzer using LLMs

##Create the extraction and analysis module

Create `analyzer.py`:

```python
import re
from io import BytesIO

import pandas as pd


COLUMNS = [
    "date", "time", "amount", "direction", "receiver", "description", "category"
]

# Only this example layout is supported by the starter PDF parser:
# 2025-01-03 09:30 | DEBIT | 250.00 | Sample Cafe | Breakfast | Food
PDF_ROW = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})\s+"
    r"(?P<time>\d{2}:\d{2})\s*\|\s*"
    r"(?P<direction>DEBIT|CREDIT)\s*\|\s*"
    r"(?P<amount>\d+(?:\.\d{1,2})?)\s*\|\s*"
    r"(?P<receiver>[^|]+)\|\s*"
    r"(?P<description>[^|]+)\|\s*"
    r"(?P<category>[^|]+)$",
    re.IGNORECASE,
)


def parse_example_lines(text):
    rows = []
    for line in text.splitlines():
        match = PDF_ROW.fullmatch(line.strip())
        if match:
            rows.append(match.groupdict())
    return pd.DataFrame(rows, columns=COLUMNS)


def extract_pdf(content, password=None):
    import pdfplumber

    with pdfplumber.open(BytesIO(content), password=password) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
    return parse_example_lines("\n".join(pages)), len(pages)


def clean_transactions(frame):
    missing = [column for column in COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))

    result = frame[COLUMNS].copy()
    result["date"] = pd.to_datetime(
        result["date"], format="%Y-%m-%d", errors="coerce"
    )
    result["time"] = result["time"].fillna("").astype(str).str.strip()
    result["amount"] = pd.to_numeric(result["amount"], errors="coerce")
    result["direction"] = (
        result["direction"].fillna("").astype(str).str.strip().str.lower()
    )
    for column in ("receiver", "description", "category"):
        result[column] = result[column].fillna("").astype(str).str.strip()
    result["category"] = result["category"].replace("", "Uncategorized")

    invalid = (
        result["date"].isna()
        | result["amount"].isna()
        | ~result["amount"].gt(0)
        | ~result["direction"].isin(["debit", "credit"])
    )
    rejected = result.loc[invalid].copy()
    accepted = result.loc[~invalid].copy()
    accepted["date"] = accepted["date"].dt.strftime("%Y-%m-%d")
    return accepted, rejected


def summarize(frame):
    spending = frame.loc[frame["direction"] == "debit"].copy()
    incoming = frame.loc[frame["direction"] == "credit", "amount"].sum()
    spending["month"] = spending["date"].str.slice(0, 7)
    categories = spending.groupby("category")["amount"].sum().sort_values(
        ascending=False
    )
    monthly = spending.groupby("month")["amount"].sum().sort_index()
    return spending, float(incoming), categories, monthly
```

##Create the Streamlit app

Create `app.py`:

```python
from io import BytesIO

import pandas as pd
import requests
import streamlit as st

from analyzer import clean_transactions, extract_pdf, summarize


st.set_page_config(page_title="UPI Analyzer", layout="wide")
st.title("Personal UPI Usage and Financial Analyzer")
st.caption("Educational demo. Use synthetic data; this is not financial advice.")

files = st.file_uploader(
    "Upload synthetic CSV files or example-format PDF files",
    type=["csv", "pdf"],
    accept_multiple_files=True,
)
password = st.text_input("PDF password, if needed", type="password")
frames = []

for uploaded in files:
    try:
        if uploaded.name.lower().endswith(".csv"):
            frame = pd.read_csv(BytesIO(uploaded.getvalue()))
        else:
            frame, pages = extract_pdf(uploaded.getvalue(), password or None)
            st.info(
                f"{uploaded.name}: {pages} pages, {len(frame)} recognized rows. "
                "Check against the original; other layouts are not supported."
            )
        frame.columns = frame.columns.str.strip().str.lower()
        clean, rejected = clean_transactions(frame)
        if not rejected.empty:
            st.warning(
                f"{uploaded.name}: {len(rejected)} invalid rows excluded. "
                "Correct the source file before using the analysis."
            )
            st.dataframe(rejected)
        if not clean.empty:
            frames.append(clean)
    except Exception as exc:
        st.error(f"Could not process {uploaded.name}: {exc}")

if not frames:
    st.info("Upload sample.csv or a supported synthetic PDF to begin.")
    st.stop()

transactions = pd.concat(frames, ignore_index=True)
spending, incoming, categories, monthly = summarize(transactions)
col1, col2, col3 = st.columns(3)
col1.metric("Outgoing", f"INR {spending['amount'].sum():,.2f}")
col2.metric("Incoming", f"INR {incoming:,.2f}")
col3.metric("Valid transactions", len(transactions))

st.subheader("Category spending")
if categories.empty:
    st.info("No debit transactions to analyze.")
else:
    st.bar_chart(categories)
st.subheader("Monthly spending")
if not monthly.empty:
    st.bar_chart(monthly)
st.subheader("Transactions to review")
threshold = st.number_input("Review spending above (INR)", min_value=0.0, value=500.0)
st.caption("A high amount is only a review cue; it does not mean waste or fraud.")
st.dataframe(spending.loc[spending["amount"] > threshold])
st.subheader("Cleaned transactions")
st.dataframe(transactions)
st.download_button(
    "Download cleaned CSV",
    transactions.to_csv(index=False).encode("utf-8"),
    file_name="cleaned_transactions.csv",
    mime="text/csv",
)

st.subheader("Local LLM suggestions")
st.write(
    "This sends category totals and monthly totals to Ollama on this machine. "
    "Use synthetic data. Review suggestions before acting on them."
)
if st.button("Generate suggestions"):
    if spending.empty:
        st.warning("Add at least one debit transaction first.")
    else:
        summary = {
            "category_totals_inr": categories.round(2).to_dict(),
            "monthly_totals_inr": monthly.round(2).to_dict(),
        }
        prompt = (
            "Give three cautious, general budgeting suggestions based only on "
            f"these synthetic spending totals: {summary}. Do not assume income, "
            "label spending as waste, or give investment advice."
        )
        try:
            response = requests.post(
                "http://127.0.0.1:11434/api/generate",
                json={"model": "llama3.2", "prompt": prompt, "stream": False},
                timeout=120,
            )
            response.raise_for_status()
            st.write(response.json()["response"])
        except (requests.RequestException, ValueError, KeyError) as exc:
            st.error(f"Local model request failed: {exc}")
```

##Run focused tests

Create `test_analyzer.py`:

```python
import unittest

import pandas as pd

from analyzer import clean_transactions, parse_example_lines, summarize


class AnalyzerTests(unittest.TestCase):
    def test_example_parser_and_summary(self):
        text = (
            "2025-01-03 09:30 | DEBIT | 250.00 | Cafe | Meal | Food\n"
            "2025-01-04 10:00 | CREDIT | 100.00 | Person | Refund | Refund\n"
            "Unrelated statement heading"
        )
        frame, rejected = clean_transactions(parse_example_lines(text))
        spending, incoming, categories, monthly = summarize(frame)
        self.assertTrue(rejected.empty)
        self.assertEqual(len(frame), 2)
        self.assertEqual(spending["amount"].sum(), 250)
        self.assertEqual(incoming, 100)
        self.assertEqual(categories["Food"], 250)
        self.assertEqual(monthly["2025-01"], 250)

    def test_invalid_rows_are_reported(self):
        rows = [{
            "date": "invalid", "time": "10:00", "amount": "-1",
            "direction": "debit", "receiver": "", "description": "",
            "category": "",
        }]
        accepted, rejected = clean_transactions(pd.DataFrame(rows))
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(rejected), 1)

    def test_repeated_transactions_are_preserved(self):
        row = {
            "date": "2025-01-01", "time": "10:00", "amount": "5",
            "direction": "debit", "receiver": "Cafe", "description": "Tea",
            "category": "Food",
        }
        accepted, rejected = clean_transactions(pd.DataFrame([row, row]))
        self.assertEqual(len(accepted), 2)
        self.assertTrue(rejected.empty)


if __name__ == "__main__":
    unittest.main()
```
