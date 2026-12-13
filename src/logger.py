
import csv
from pathlib import Path
from datetime import datetime


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / "logs"

AUDIT_LOG = LOG_DIR / "audit_log.csv"
GENAI_LOG = LOG_DIR / "genai_log.csv"


def initialize_logs():

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if not AUDIT_LOG.exists():
        with open(AUDIT_LOG, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                "timestamp",
                "question",
                "status"
            ])

    if not GENAI_LOG.exists():
        with open(GENAI_LOG, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                "timestamp",
                "question",
                "answer",
                "sources"
            ])


def log_query(question, answer, sources=None):

    initialize_logs()

    timestamp = datetime.now().isoformat(timespec="seconds")

    status = (
        "UNANSWERED"
        if answer.strip() == "I_DONT_KNOW"
        else "ANSWERED"
    )

    with open(AUDIT_LOG, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            timestamp,
            question,
            status
        ])

    with open(GENAI_LOG, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            timestamp,
            question,
            answer,
            "; ".join(sources or [])
        ])
