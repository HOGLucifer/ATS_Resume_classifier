import argparse
from pathlib import Path

from config import INCOMING_DATA_DIR, MODELS_DIR
from ats_ranking import run_ats_ranking

def parse_args():
    parser = argparse.ArgumentParser(
        description="ATS ranking for incoming resumes"
    )

    parser.add_argument(
        "--jd",
        required=True,
        help="JD key from JD JSON (e.g. data_scientist)"
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Number of top resumes to return"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=INCOMING_DATA_DIR / "resume_data.csv",
        help="Incoming resumes CSV"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    output_path = (
        args.output
        if args.output is not None
        else MODELS_DIR / f"ats_ranking_{args.jd}_incoming.csv"
    )

    run_ats_ranking(
        jd_key=args.jd,
        top_k=args.top_k,
        incoming_csv=args.input,
        output_csv=output_path,
    )


if __name__ == "__main__":
    main()
