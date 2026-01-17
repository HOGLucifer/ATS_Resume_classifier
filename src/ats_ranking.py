import joblib
import json
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

from utils.text_preprocessing import preprocess_text
from config import MODELS_DIR, JD_DIR, INCOMING_DATA_DIR


def run_ats_ranking(
    jd_key: str,
    top_k: int,
    incoming_csv: Path,
    output_csv: Path,
):
    # Load JD JSON
    with open(JD_DIR / "JdTemplate.json", "r", encoding="utf-8") as f:
        jd_templates = json.load(f)

    if jd_key not in jd_templates:
        raise ValueError(
            f"JD key '{jd_key}' not found. Available keys: {list(jd_templates.keys())}"
        )

    jd_title = jd_templates[jd_key]["title"]
    jd_text = jd_templates[jd_key]["description"]

    print("Using JD:", jd_title)

    # Preprocess JD
    jd_clean = preprocess_text(jd_text)

    # Load frozen artifacts
    vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
    classifier = joblib.load(MODELS_DIR / "logistic_regression_model.joblib")
    
    # Load incoming resumes
    print(incoming_csv)
    incoming_df = pd.read_csv(incoming_csv)

    # Choose text columns (adjust if needed)
    TEXT_COLUMNS = [
        "skills",
        "degree_names",
        "major_field_of_studies",
        "responsibilities",
        "certification_skills"
    ]                   # adjust to incoming CSV

    missing = [c for c in TEXT_COLUMNS if c not in incoming_df.columns]
    if missing:
        raise ValueError(f"Missing columns in incoming CSV: {missing}")

    # Build resume text
    incoming_df["Resume_text"] = (
        incoming_df[TEXT_COLUMNS]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )

    incoming_df["Resume_clean"] = incoming_df["Resume_text"].apply(preprocess_text)

    # Classify resumes
    resume_vectors = vectorizer.transform(incoming_df["Resume_clean"])
    incoming_df["Predicted_Category"] = classifier.predict(resume_vectors)

    # Filter by JD role
    filtered_df = incoming_df[
        incoming_df["Predicted_Category"] == jd_title
    ]

    if filtered_df.empty:
        raise ValueError(
            f"No incoming resumes match JD role '{jd_title}'"
        )

    # ATS similarity
    jd_vector = vectorizer.transform([jd_clean])
    filtered_vectors = vectorizer.transform(filtered_df["Resume_clean"])

    filtered_df = filtered_df.copy()
    filtered_df["ATS_score"] = cosine_similarity(
        jd_vector, filtered_vectors
    )[0]

    # Rank
    ranked_df = filtered_df.sort_values(
        by="ATS_score", ascending=False
    )

    top_resumes = ranked_df.head(top_k)
    print("\nTop", top_k, "ranked resumes:")
    print(top_resumes[["Predicted_Category", "ATS_score"]])

    # Save output
    top_resumes.to_csv(output_csv, index=False)

    print(f"\nTop {top_k} resumes saved to: {output_csv}")

    return top_resumes
