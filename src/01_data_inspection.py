import pandas as pd
from config import DATA_RAW_DIR
from utils.safe_print import safe_print

"""DEFINE THE RAW DATA PATH"""
FILE_NAME = "UpdatedResumeDataSet.csv"
FILE_PATH = DATA_RAW_DIR / FILE_NAME

"""LOAD THE DATASET"""
df = pd.read_csv(FILE_PATH)
print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns)


"""PREVIEW THE DATA"""
print("\nFirst 5 categories:")
safe_print(df["Category"].head().astype(str).to_string())

print("\nFirst 5 resume previews (200 chars):")
safe_print(df["Resume"].head().astype(str).str[:200].to_string())


"""VERIFY REQUIRED COLUMNS EXIST"""
required_columns = {"Resume", "Category"}
missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing required columns: {missing}")
else:
    print("\nAll required columns are present.")


"""CHECK CLASS DISTRIBUTION"""
print("\nCategory distribution:")
print(df["Category"].value_counts())


"""CHECK FOR MISSING VALUES"""
print("\nMissing values per column:")
print(df.isnull().sum())


"""CHECK FOR DUPLICATE RESUMES"""
duplicate_count = df["Resume"].duplicated().sum()
print(f"\nNumber of duplicate resumes: {duplicate_count}")


"""BASIC SANITY CHECKS"""
assert df.shape[0] > 0, "Dataset is empty"
assert df["Resume"].str.len().min() > 0, "Empty resume text found"
assert df["Category"].str.len().min() > 0, "Empty category label found"


"""END-OF-SCRIPT MARKER"""
print("\nPhase 1 Data inspection complete.")