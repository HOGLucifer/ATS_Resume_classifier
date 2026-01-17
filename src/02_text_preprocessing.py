# NOTE:
# - Duplicates are intentionally preserved
# - No stopword removal at this stage
# - No stemming / lemmatization

import pandas as pd
import re
from utils.safe_print import safe_print
from config import DATA_RAW_DIR, DATA_PROCESSED_DIR


FILE_NAME = "UpdatedResumeDataSet.csv"
raw_path = DATA_RAW_DIR / FILE_NAME
processed_path = DATA_PROCESSED_DIR / "resumes_preprocessed.csv"


"""LOAD AND VERIFY RAW DATASET"""
df = pd.read_csv(raw_path)

assert "Resume" in df.columns
assert "Category" in df.columns


def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Remove control characters (non-printable)
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


"""APPLY PREPROCESSING TO RESUMES ONLY"""
df["Resume_clean"] = df["Resume"].apply(preprocess_text)


"""SANITY CHECKS"""
assert df["Resume_clean"].isnull().sum() == 0
assert df["Resume_clean"].str.len().min() > 0


"""INSPECT BEFORE AND AFTER"""
print("\nOriginal resume (first 300 chars):")
safe_print(df["Resume"].iloc[0][:300])

print("\nCleaned resume (first 300 chars):")
safe_print(df["Resume_clean"].iloc[0][:300])


"""CREATE THE PROCESSED DATAFRAME EXPLICITLY"""
processed_df = pd.DataFrame({
    "Resume": df["Resume_clean"],
    "Category": df["Category"]
})


"""SAVE THE PROCESSED DATA"""
processed_df.to_csv(processed_path, index=False)
assert list(processed_df.columns) == ["Resume", "Category"]


"""END-OF-SCRIPT MARKER"""
print("\nPhase 2 preprocessing complete.")
print(f"Saved to: {processed_path}")
print(processed_df.columns)