import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from config import DATA_PROCESSED_DIR, MODELS_DIR
import joblib

INPUT_FILE = "resumes_final.csv"
input_path = DATA_PROCESSED_DIR / INPUT_FILE

vectorizer_path = MODELS_DIR / "tfidf_vectorizer.joblib"


"""LOAD THE FINAL DATASET"""
df = pd.read_csv(input_path)
assert list(df.columns) == ["Resume", "Category"]
assert df.shape[0] > 0  #CHECKS IF THE DATASET IS EMPTY OR NOT


"""SEPARATE INPUTS AND LABELS"""
X_text = df["Resume"]
y = df["Category"]


"""TRAIN/TEST SPLIT (BEFORE LEARNING)"""
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("Train size:", X_train_text.shape[0])
print("Test size:", X_test_text.shape[0])


"""INTIALIZE THE VECTORIZER"""
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2
)


"""FIT ONLY ON TRAINING SET"""
X_train = vectorizer.fit_transform(X_train_text)


"""TRANSFORM TEST TEXT"""
X_test = vectorizer.transform(X_test_text)


"""SANITY CHECKS ON FEATURE MATRICES"""
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

assert X_train.shape[1] == X_test.shape[1]
assert X_train.shape[0] == y_train.shape[0]
assert X_test.shape[0] == y_test.shape[0]


"""PERSIST THE VECTORIZER"""
joblib.dump(vectorizer, vectorizer_path)

print("Vectorizer saved to:", vectorizer_path)


"""SAVE SPLIT DATA"""
joblib.dump(
    (X_train, X_test, y_train, y_test),
    MODELS_DIR / "train_test_split.joblib"
)
print("Split the saved to:", vectorizer_path)

"""END-OF-SCRIPT MARKER"""
print("\nPhase 5 vectorization complete.")