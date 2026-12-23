"""Resolve the frozen demo models and their local checkpoint files."""

import hashlib
import json
from pathlib import Path


DEMO = Path(__file__).resolve().parent.parent
FROZEN = DEMO / "server" / "frozen"
CHECKPOINTS = DEMO.parent / "checkpoints"
TASKS = {
    "brain": ("BraTS", "BraTS 2019", "Whole tumour", "FLAIR MRI", 0),
    "atrium": ("LA", "LA Dataset", "Left atrial cavity", "Cardiac MRI", 2),
}
MODELS = {"baseline": "SemiSAM+ baseline", "cps": "CPS-SemiSAM+"}
BUDGETS = (1, 2, 3, 5)


def checked(path: Path, expected: str) -> Path:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return path


def read_protocol() -> dict:
    return json.loads((FROZEN / "protocol.json").read_text(encoding="utf-8"))


def checkpoint_path(job: dict) -> Path:
    return CHECKPOINTS / job["checkpoint"]["file"]


def selected_jobs(protocol: dict, task: str, mode: str, budget: int) -> list[dict]:
    dataset = TASKS[task][0]
    jobs = {
        job["family"]: job
        for job in protocol["jobs"]
        if job["kind"] == "main" and job["dataset"] == dataset and job["labelled"] == budget
    }
    return [jobs[family] for family in MODELS if mode in (family, "both")]
