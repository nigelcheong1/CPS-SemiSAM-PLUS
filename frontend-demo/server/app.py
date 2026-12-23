"""Loopback API and production frontend server for the local defense demo."""

import argparse
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile
from starlette.middleware.trustedhost import TrustedHostMiddleware
import torch
import uvicorn

from server.archive import BUDGETS, DEMO, MODELS, TASKS, checkpoint_path, read_protocol, selected_jobs
from server.jobs import ASSETS, JobStore, execute_job
from server.volumes import MAX_UPLOAD_BYTES, SOURCE_EXTENSIONS


log = logging.getLogger(__name__)
BODY_LIMIT = 2 * MAX_UPLOAD_BYTES + 16 * 1024
CHUNK = 1024 * 1024


def check_runtime() -> tuple[dict, str | None]:
    protocol = read_protocol()
    if not torch.cuda.is_available():
        return protocol, "Live inference requires an NVIDIA GPU and a CUDA-enabled PyTorch installation."
    if not any(checkpoint_path(model).is_file() for model in protocol["jobs"]):
        return protocol, "Add the demo checkpoints to the repository's checkpoints directory."
    return protocol, None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.protocol, app.state.runtime_error = check_runtime()
    run_dir = DEMO / "run"
    run_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="live-mri-", dir=run_dir) as directory:
        app.state.store = JobStore(Path(directory))
        try:
            yield
        finally:
            app.state.store.pool.shutdown(cancel_futures=True)


app = FastAPI(
    title="Local CPS-SemiSAM+ inference", lifespan=lifespan,
    docs_url=None, redoc_url=None, openapi_url=None,
)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@app.get("/api/health")
def health(request: Request):
    error = request.app.state.runtime_error
    return {"available": error is None, **({"error": error} if error else {})}


def validate_request(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin:
        try:
            parsed = urlsplit(origin)
        except ValueError as error:
            raise HTTPException(403, "Use the local defense demo to start a run.") from error
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost"}:
            raise HTTPException(403, "Use the local defense demo to start a run.")

    try:
        length = int(request.headers.get("content-length", ""))
        if length < 0:
            raise ValueError
    except ValueError as error:
        raise HTTPException(411, "The local upload requires a known file length.") from error
    if length > BODY_LIMIT:
        raise HTTPException(413, "Each MRI or expert label file must be 80 MB or smaller.")


async def save_upload(file: UploadFile, target: Path) -> None:
    with target.open("wb") as stream:
        while chunk := await file.read(CHUNK):
            stream.write(chunk)


@app.post("/api/jobs", status_code=202)
async def submit(request: Request):
    validate_request(request)
    if error := request.app.state.runtime_error:
        raise HTTPException(503, error)
    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        raise HTTPException(415, "Use the MRI upload form.")

    async with request.form(max_files=2, max_fields=3, max_part_size=4096) as form:
        task, mode, budget = form.get("task"), form.get("mode"), form.get("budget")
        if task not in tuple(TASKS) or mode not in (*MODELS, "both") or budget not in tuple(map(str, BUDGETS)):
            raise HTTPException(422, "Choose a supported MRI task, run mode and training budget.")
        file = form.get("file")
        filename = (file.filename or "").lower() if isinstance(file, UploadFile) else ""
        extension = next((suffix for suffix in (".h5", *SOURCE_EXTENSIONS) if filename.endswith(suffix)), None)
        if len(form.getlist("file")) != 1 or not isinstance(file, UploadFile) or extension is None:
            raise HTTPException(422, "Choose an MRI volume in .h5, .nii.gz or .nrrd format.")
        if not file.size:
            raise HTTPException(422, "The file is empty. Choose an MRI volume.")
        if file.size > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Choose an MRI volume smaller than 80 MB.")

        reference = form.get("reference")
        reference_extension = None
        if reference is not None:
            if (extension not in SOURCE_EXTENSIONS or len(form.getlist("reference")) != 1
                    or not isinstance(reference, UploadFile) or not reference.size):
                raise HTTPException(422, "Expert label must be one .nii.gz or .nrrd mask paired with a NIfTI or NRRD MRI.")
            filename = (reference.filename or "").lower()
            reference_extension = next((suffix for suffix in SOURCE_EXTENSIONS if filename.endswith(suffix)), None)
            if reference_extension is None:
                raise HTTPException(422, "Expert label must be in .nii.gz or .nrrd format.")
            if reference.size > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Expert label must be 80 MB or smaller.")

        models = selected_jobs(request.app.state.protocol, task, mode, int(budget))
        missing = [checkpoint_path(model).name for model in models if not checkpoint_path(model).is_file()]
        if missing:
            raise HTTPException(503, f"Add the selected checkpoints to the checkpoints directory: {', '.join(missing)}.")
        store = request.app.state.store
        job = store.reserve()
        if not job:
            raise HTTPException(409, "A segmentation is already running. Wait for the current run.")
        try:
            source = job.directory / ("upload" + extension)
            await save_upload(file, source)
            reference_path = None
            if reference_extension is not None:
                reference_path = job.directory / ("expert-label" + reference_extension)
                await save_upload(reference, reference_path)
            store.pool.submit(execute_job, job, task, models, source, reference_path)
        except BaseException:
            store.discard(job.id)
            raise
    return {"id": job.id}


def get_job(request: Request, job_id: str):
    job = request.app.state.store.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "This local run is no longer available.")
    return job


@app.get("/api/jobs/{job_id}")
def job_status(request: Request, job_id: str):
    return JSONResponse(get_job(request, job_id).status(), headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/{job_id}/assets/{basename}")
def asset(request: Request, job_id: str, basename: str):
    job = get_job(request, job_id)
    if basename not in ASSETS or job.status()["state"] != "ready":
        raise HTTPException(404, "This result image is unavailable.")
    path = job.directory / basename
    if not path.is_file():
        raise HTTPException(404, "This result image is unavailable.")
    return FileResponse(path, headers={"Cache-Control": "no-store"})


@app.delete("/api/jobs/{job_id}", status_code=204)
async def delete(request: Request, job_id: str):
    job = get_job(request, job_id)
    if job.status()["state"] in {"queued", "running"}:
        raise HTTPException(409, "The run is still processing.")
    request.app.state.store.discard(job_id)


if (DEMO / "dist" / "index.html").is_file():
    app.mount("/", StaticFiles(directory=DEMO / "dist", html=True), name="frontend")
else:
    @app.get("/")
    def build_notice():
        return {"message": "Use the Vite dev server or build the frontend before starting this service."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=4764)
    options = parser.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=options.port, proxy_headers=False)
