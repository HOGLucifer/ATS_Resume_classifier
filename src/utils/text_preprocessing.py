import re

def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Remove control characters (non-printable)
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text