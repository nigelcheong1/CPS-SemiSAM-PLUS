"""Run isolated archived students and publish their slice assets."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Lock, Timer
import time
from uuid import uuid4

import numpy as np

from server.archive import DEMO, MODELS, TASKS
from server.atlas import write_atlases
from server.nifti import prepare_volume_pair
from server.surfaces import write_surfaces
from server.volumes import UploadError, load_volume


log = logging.getLogger(__name__)
ASSETS = {
    "input.webp", "baseline.png", "cps.png", "reference.png",
    "surface-baseline.bin", "surface-cps.bin", "surface-reference.bin", "surface-brain.bin",
}
WORKER_TIMEOUT = 180
HISTORY_LIMIT = 8


class WorkerError(RuntimeError):
    """GPU service error with a safe public description."""


@dataclass
class Job:
    id: str
    directory: Path
    snapshot: dict = field(default_factory=lambda: {
        "state": "queued", "stage": "Waiting for validation", "progress": None,
    })
    lock: Lock = field(default_factory=Lock)

    def update(self, **snapshot) -> None:
        with self.lock:
            self.snapshot = snapshot

    def status(self) -> dict:
        with self.lock:
            return self.snapshot.copy()


class JobStore:
    def __init__(self, root: Path):
        self.root = root
        self.jobs: dict[str, Job] = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h5-run")

    def reserve(self) -> Job | None:
        if any(job.status()["state"] in {"queued", "running"} for job in self.jobs.values()):
            return None
        if len(self.jobs) >= HISTORY_LIMIT:
            oldest = next(iter(self.jobs))
            self.discard(oldest)
        key = uuid4().hex
        directory = self.root / key
        directory.mkdir()
        job = Job(key, directory)
        self.jobs[key] = job
        return job

    def discard(self, job_id: str) -> None:
        job = self.jobs.pop(job_id, None)
        if job:
            shutil.rmtree(job.directory, ignore_errors=True)


def run_student(job: Job, model: dict, slot: int, count: int) -> tuple[np.ndarray, float]:
    family = model["family"]
    stage = "Running " + MODELS[family]
    job.update(state="running", stage="Loading " + MODELS[family], progress=None,
               detail=f"{model['id']} · Pass {slot + 1} of {count}")
    mask_path = job.directory / f"{family}.npy"
    arguments = [
        sys.executable, "-B", "-u", "-m", "server.worker", model["id"],
        str(job.directory / "image.npy"), str(mask_path),
    ]
    result = None
    # The archive uses colliding module names for the baseline and CPS families.
    # Their PyTorch/CUDA contexts also remain isolated in separate processes.
    with (job.directory / "worker.log").open("w+", encoding="utf-8") as worker_log:
        with subprocess.Popen(
            arguments, cwd=DEMO, stdout=subprocess.PIPE, stderr=worker_log, text=True,
            encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            timeout = Timer(WORKER_TIMEOUT, process.kill)
            timeout.start()
            try:
                for line in process.stdout:
                    if not line.startswith('{"done": '):
                        continue
                    event = json.loads(line)
                    done, total = event["done"], event["total"]
                    job.update(state="running", stage=stage,
                               detail=f"Patch {done} of {total} · {model['id']}",
                               progress=(slot + done / total) / count)
                    if "seconds" in event:
                        result = event["seconds"]
                if process.wait() or result is None:
                    worker_log.seek(0)
                    log.error("Frozen worker %s failed: %s", model["id"], worker_log.read()[-3500:])
                    raise WorkerError(
                        f"The local {MODELS[family]} checkpoint did not complete. Try the run again."
                    )
            finally:
                timeout.cancel()
    return np.load(mask_path, allow_pickle=False), result


def dice_score(prediction: np.ndarray, reference: np.ndarray) -> float:
    foreground = int(prediction.sum()) + int(reference.sum())
    return 2 * int((prediction & reference).sum()) / foreground if foreground else 1.0


def make_result(
    job: Job, task: str, models: list[dict], source: Path, reference_path: Path | None = None,
) -> dict:
    _, title, modality, axis = TASKS[task][1:]
    if source.suffix == ".h5":
        input_format = "h5"
        job.update(state="running", stage="Validating prepared volume", progress=None)
        image, reference = load_volume(source)
    else:
        input_format, display_format = ("nrrd", "NRRD") if source.suffix == ".nrrd" else ("nifti", "NIfTI")
        job.update(state="running", stage=f"Preprocessing {display_format}", progress=None, detail=modality)
        image, reference = prepare_volume_pair(source, task, reference_path)
    np.save(job.directory / "image.npy", image, allow_pickle=False)
    masks = {}
    base = f"/api/jobs/{job.id}/assets"
    panels = [{"kind": "input", "url": f"{base}/input.webp"}]
    start = time.monotonic()
    inference_seconds = 0.0
    for slot, model in enumerate(models):
        kind = model["family"]
        prediction, seconds = run_student(job, model, slot, len(models))
        masks[kind] = prediction
        inference_seconds += seconds
        panel = {"kind": kind, "url": f"{base}/{kind}.png", "model": model["id"]}
        if reference is not None:
            panel["dice"] = dice_score(prediction, reference)
        panels.append(panel)
    if reference is not None:
        masks["reference"] = reference
        panels.append({"kind": "reference", "url": f"{base}/reference.png"})

    job.update(state="running", stage="Preparing linked MRI slices", progress=None)
    geometry = write_atlases(job.directory, image, masks, axis)
    job.update(state="running", stage="Preparing 3D surfaces", progress=None)
    surfaces = None
    try:
        surfaces = write_surfaces(job.directory, image, masks, axis, task, base)
    except Exception:
        log.exception("3D preparation failed. The 2D result is still available.")
    return {
        "key": task, "title": title, "dataset": "Live upload", "modality": modality,
        "shape": list(image.shape), "axis": axis, "panels": panels, "inputFormat": input_format,
        **geometry, "seconds": round(time.monotonic() - start, 2),
        "inferenceSeconds": round(inference_seconds, 3),
        "budget": models[0]["labelled"],
        "surfaces": surfaces,
    }


def execute_job(
    job: Job, task: str, models: list[dict], source: Path, reference_path: Path | None = None,
) -> None:
    try:
        result = make_result(job, task, models, source, reference_path)
        snapshot = {"state": "ready", "stage": "Results ready", "progress": 1, "result": result}
    except (UploadError, WorkerError) as error:
        snapshot = {"state": "failed", "stage": "Run stopped", "progress": None, "error": str(error)}
    except Exception:
        log.exception("Local segmentation job failed")
        snapshot = {
            "state": "failed", "stage": "Run stopped", "progress": None,
            "error": "The local service could not finish the run. Correct the input or try again.",
        }
    finally:
        transients = [source, *(job.directory / name for name in ("image.npy", "baseline.npy", "cps.npy", "worker.log"))]
        if reference_path is not None:
            transients.append(reference_path)
        for transient in transients:
            try:
                transient.unlink(missing_ok=True)
            except OSError:
                log.warning("Could not remove a temporary job file: %s", transient, exc_info=True)
    job.update(**snapshot)
