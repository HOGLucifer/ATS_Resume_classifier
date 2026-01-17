import pandas as pd
from config import DATA_PROCESSED_DIR

INPUT_FILE = "resumes_preprocessed.csv"
input_path = DATA_PROCESSED_DIR / INPUT_FILE

OUTPUT_FILE = "resumes_final.csv"
output_path = DATA_PROCESSED_DIR / OUTPUT_FILE


"""LOAD PROCESSED DATA"""
df = pd.read_csv(input_path)
assert list(df.columns) == ["Resume", "Category"]


"""RE-MEASURE REALITY (POST-PREPROCESSING)"""
print("Dataset size:", df.shape)
print("\nCategory distribution:")
print(df["Category"].value_counts())

duplicate_count = df["Resume"].duplicated().sum()
print("\nExact duplicate resumes:", duplicate_count)


# POLICY:
# Exact duplicate resumes are PRESERVED.
# Rationale:
# - ATS systems encounter repeated resumes
# - Removing duplicates would distort frequency-based signals
# - Deduplication can be revisited as an experiment later


"""DECIDE ON EMPTY OR NEAR-EMPTY RESUME"""
empty_count = (df["Resume"].str.len() == 0).sum()
print("Empty resumes:", empty_count)


# POLICY:
# Remove resumes with zero-length text (non-informative)


"""REMOVING RESUMES THAT ARE EMPTY"""
df = df[df["Resume"].str.len() > 0]
df = df.reset_index(drop=True)


"""DECIDE ON CATEGORY VALIDITY"""
invalid_labels = df["Category"].isnull().sum()
print("Missing category labels:", invalid_labels)


# INTENTIONALLY NOT DONE:
# - No class balancing
# - No undersampling or oversampling
# - No label merging
# - No heuristic relabeling


"""SAVE FINAL TRAINING DATASER"""
df.to_csv(output_path, index=False)
print("\nFinal dataset saved to:", output_path)
print("Final dataset size:", df.shape)


"""END-OF-SCRIPT MARKER"""
print("\nPhase 3 Data policy cleaning complete.")
print(f"Saved to: {output_path}")
print(df.columns)