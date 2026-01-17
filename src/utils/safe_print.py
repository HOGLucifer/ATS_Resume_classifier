def safe_print(text):
    """
    Safely print text containing Unicode characters
    without crashing Windows consoles (cp1252).
    """
    if text is None:
        print("")
        return

    try:
        print(text)
    except UnicodeEncodeError:
        print(
            str(text)
            .encode("ascii", errors="ignore")
            .decode("ascii")
        )
