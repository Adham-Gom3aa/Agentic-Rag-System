"""
Run once after downloading the project:

    python setup_project.py

It asks for your Gemini API key and creates the .env file for you
(no renaming needed). It also creates the data folders.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"
TEMPLATE = ROOT / ".env.example"


def main() -> None:
    for folder in ("data/documents", "data/index", "eval/results"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)

    if ENV_FILE.exists():
        answer = input(".env already exists. Replace your key? (y/N): ").strip().lower()
        if answer != "y":
            print("Kept your existing .env. Setup done.")
            return

    key = ""
    while not key:
        key = input("Paste your Gemini API key (from https://aistudio.google.com/apikey): ").strip()

    lines = TEMPLATE.read_text(encoding="utf-8").splitlines() if TEMPLATE.exists() else [
        "LLM_PROVIDER=openai_compatible",
        "LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai",
        "LLM_API_KEY=",
        "LLM_MODEL=gemini-3.5-flash-lite",
    ]
    lines = [f"LLM_API_KEY={key}" if line.startswith("LLM_API_KEY=") else line for line in lines]
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("Saved your key to .env (it is never uploaded to GitHub).")
    print("Next: put the rulebooks from Google Drive into data/documents/")


if __name__ == "__main__":
    main()
