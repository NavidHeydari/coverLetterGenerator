import argparse
import sys
from datetime import date
from pathlib import Path

from langchain_ollama import ChatOllama

from agents.cover_letter_critic import run_cover_letter_critic
from agents.cover_letter_writer import run_cover_letter_writer
from agents.job_analyzer import run_job_analyzer
from agents.job_fetcher import run_job_fetcher
from agents.resume_parser import run_resume_parser
from config import load_config


def build_output_path(output_dir: str) -> Path:
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    path = base / f"cover_letter_{today}.txt"
    counter = 2
    while path.exists():
        path = base / f"cover_letter_{today}_{counter}.txt"
        counter += 1
    return path


def run_pipeline(job_url: str, resume_path: str) -> None:
    config = load_config()
    llm = ChatOllama(
        model=config["ollama"]["model"],
        base_url=config["ollama"]["base_url"],
    )
    letter_format = config["cover_letter"]["format"]
    output_dir = config["output"]["directory"]

    print("Step 1/5: Fetching job description...")
    job_description = run_job_fetcher(job_url, llm)

    print("Step 2/5: Analyzing job requirements...")
    job_analysis = run_job_analyzer(job_description, llm)

    print("Step 3/5: Parsing resume...")
    candidate_profile = run_resume_parser(resume_path, llm)

    print("Step 4/5: Writing cover letter draft...")
    draft = run_cover_letter_writer(job_analysis, candidate_profile, letter_format, llm)

    print("Step 5/5: Refining cover letter...")
    final = run_cover_letter_critic(draft, job_analysis, llm)

    output_path = build_output_path(output_dir)
    output_path.write_text(final, encoding="utf-8")
    print(f"\nCover letter saved to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a targeted cover letter from a job URL and PDF resume."
    )
    parser.add_argument("--job-url", required=True, help="URL of the job posting")
    parser.add_argument("--resume", required=False, help="Path to resume PDF")
    args = parser.parse_args()

    config = load_config()
    resume_path = args.resume or config["cover_letter"].get("default_resume", "")

    if not resume_path:
        print("Error: --resume is required (or set cover_letter.default_resume in config.yaml)")
        sys.exit(1)

    run_pipeline(args.job_url, resume_path)


if __name__ == "__main__":
    main()
