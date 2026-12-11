import asyncio
import logging
import os
import time
import uuid
from logging import FileHandler
from pathlib import Path
from typing import List, Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import Response, FileResponse

from models import get_model_and_tokenizer
from generation import generate_synthesis
from utils import extract_text_from_docx, strip_batch_boilerplate


app = FastAPI(title="SOILL Review Summarization API")


LOG_DIR = Path(os.getenv("LOG_DIR", "/app/logs")) #These are links inside the docker environment
LOG_FILE = LOG_DIR / "all_logs.logs"

ERROR_MESSAGES_FILE = Path( #These are links inside the docker environment
    os.getenv(
        "ERROR_MESSAGES_FILE",
        "/app/messages/error_messages.txt"
    )
)


LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("soill")
logger.setLevel(logging.INFO)

if not logger.handlers:
    file_handler = FileHandler(
        LOG_FILE,
        mode="a",
        encoding="utf-8"
    )

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.propagate = False


def load_error_messages() -> dict[str, str]:
    """
    Loads user-facing error messages from error_messages.txt.

    Expected format:

        ERROR_CATEGORY=Message shown to the user
    """

    messages = {}

    if not ERROR_MESSAGES_FILE.exists():
        raise FileNotFoundError(
            f"Error message file not found: {ERROR_MESSAGES_FILE}"
        )

    with ERROR_MESSAGES_FILE.open("r", encoding="utf-8") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.strip()

            if not line or line.startswith("#"):
                continue

            if "=" not in line:
                raise ValueError(
                    f"Invalid error message format on line {line_number}"
                )

            category, message = line.split("=", 1)

            category = category.strip()
            message = message.strip()

            if not category or not message:
                raise ValueError(
                    f"Invalid error message configuration on line {line_number}"
                )

            messages[category] = message

    return messages


ERROR_MESSAGES = {}


def user_friendly_error(category: str) -> str:
    """
    Returns the configured user-facing message for an error category.
    """

    return ERROR_MESSAGES.get(
        category,
        ERROR_MESSAGES.get(
            "INTERNAL_ERROR",
            "An unexpected server error occurred."
        )
    )


def classify_error(err: Exception) -> str:
    """
    Converts technical exceptions into safe categories
    that can be shown to the user.
    """

    error_text = str(err).lower()
    error_type = type(err).__name__.lower()

    if (
        "out of memory" in error_text
        or "cuda out of memory" in error_text
        or "cudaoutofmemoryerror" in error_type
    ):
        return "GPU_OOM"

    if (
        "cuda" in error_text
        or "cudnn" in error_text
        or "cublas" in error_text
        or "torch.cuda" in error_text
    ):
        return "GPU_ERROR"

    if (
        "docx" in error_text
        or "zip" in error_text
        or "document" in error_text
    ):
        return "DOCUMENT_ERROR"

    if isinstance(err, MemoryError):
        return "SYSTEM_MEMORY_ERROR"

    return "INTERNAL_ERROR"


gpu_lock = asyncio.Lock()


jobs: Dict[str, Dict[str, Any]] = {}


@app.on_event("startup")
async def startup_event():
    logger.info("SOILL application starting")

    try:
        global ERROR_MESSAGES

        ERROR_MESSAGES = load_error_messages()

        logger.info(
            "Loaded %d user-facing error messages from %s",
            len(ERROR_MESSAGES),
            ERROR_MESSAGES_FILE
        )

        logger.info("Loading model and tokenizer")

        get_model_and_tokenizer()

        logger.info("Model and tokenizer loaded successfully")
        logger.info("SOILL application startup completed")

    except Exception:
        logger.exception("APPLICATION_STARTUP_ERROR")
        raise


@app.get("/")
async def serve_ui():
    return FileResponse("index.html")


async def process_job_in_background(
    job_id: str,
    cleaned_texts: list[str],
    file_names: list[str]
):
    """
    Waits for GPU access and runs inference.
    """

    logger.info(
        "job=%s | status=waiting_for_gpu | files=%d",
        job_id,
        len(file_names)
    )

    async with gpu_lock:

        jobs[job_id]["status"] = "processing"

        processing_start = time.perf_counter()

        logger.info(
            "job=%s | status=processing | gpu_lock=acquired",
            job_id
        )

        try:
            loop = asyncio.get_running_loop()

            result_text = await loop.run_in_executor(
                None,
                generate_synthesis,
                cleaned_texts,
                file_names
            )

            processing_time = time.perf_counter() - processing_start

            jobs[job_id]["status"] = "completed"
            jobs[job_id]["result"] = result_text

            logger.info(
                "job=%s | status=completed | processing_time=%.3fs",
                job_id,
                processing_time
            )

        except Exception as err:

            processing_time = time.perf_counter() - processing_start
            category = classify_error(err)

            jobs[job_id]["status"] = "failed"
            jobs[job_id]["error"] = user_friendly_error(category)

            logger.error(
                "job=%s | status=failed | category=%s | "
                "processing_time=%.3fs | exception_type=%s",
                job_id,
                category,
                processing_time,
                type(err).__name__
            )

            logger.exception(
                "job=%s | detailed_exception",
                job_id
            )

        finally:

            logger.info(
                "job=%s | gpu_lock=released",
                job_id
            )


@app.post("/analyze")
async def analyze_reviews(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...)
):
    """
    Submits files and immediately returns a Job ID.
    """

    request_start = time.perf_counter()

    logger.info(
        "analyze_request | files_received=%d",
        len(files)
    )

    if not files:

        logger.warning(
            "analyze_request | rejected=no_files"
        )

        raise HTTPException(
            status_code=400,
            detail="No files uploaded."
        )

    raw_texts = []
    file_names = []

    for file in files:

        if not file.filename.endswith(".docx"):

            logger.warning(
                "file_rejected | filename=%s | reason=not_docx",
                file.filename
            )

            continue

        try:
            content_bytes = await file.read()

            logger.info(
                "file_received | filename=%s | size_bytes=%d",
                file.filename,
                len(content_bytes)
            )

            extracted = extract_text_from_docx(content_bytes)

            if extracted:

                raw_texts.append(extracted)
                file_names.append(file.filename)

                logger.info(
                    "file_processed | filename=%s | status=success",
                    file.filename
                )

            else:

                logger.warning(
                    "file_processed | filename=%s | status=no_text",
                    file.filename
                )

        except Exception as err:

            category = classify_error(err)

            logger.error(
                "file_processing_error | filename=%s | "
                "category=%s | exception_type=%s",
                file.filename,
                category,
                type(err).__name__
            )

            logger.exception(
                "file_processing_error | filename=%s | detailed_exception",
                file.filename
            )

    if not raw_texts:

        logger.warning(
            "analyze_request | rejected=no_readable_text"
        )

        raise HTTPException(
            status_code=400,
            detail="No readable text found in uploaded files."
        )

    cleaned_texts = strip_batch_boilerplate(
        raw_texts,
        threshold=0.5
    )

    job_id = str(uuid.uuid4())

    jobs[job_id] = {
        "status": "queued",
        "result": None,
        "error": None
    }

    request_time = time.perf_counter() - request_start

    logger.info(
        "job=%s | status=queued | files=%d | "
        "request_processing_time=%.3fs",
        job_id,
        len(file_names),
        request_time
    )

    background_tasks.add_task(
        process_job_in_background,
        job_id,
        cleaned_texts,
        file_names
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Generation under process. Query /status/{job_id} for updates."
    }


@app.get("/status/{job_id}")
async def check_status(job_id: str):

    if job_id not in jobs:

        logger.warning(
            "status_request | job=%s | result=not_found",
            job_id
        )

        raise HTTPException(
            status_code=404,
            detail="Job ID not found."
        )

    job = jobs[job_id]

    response = {
        "job_id": job_id,
        "status": job["status"]
    }

    if job["status"] == "failed":

        response["error"] = job["error"]

    elif job["status"] == "completed":

        response["message"] = (
            "Job completed. Fetch result via GET /result/" + job_id
        )

    return response


@app.get("/result/{job_id}")
async def fetch_result(job_id: str):

    if job_id not in jobs:

        logger.warning(
            "result_request | job=%s | result=not_found",
            job_id
        )

        raise HTTPException(
            status_code=404,
            detail="Job ID not found."
        )

    job = jobs[job_id]

    if job["status"] != "completed":

        logger.warning(
            "result_request | job=%s | result=not_ready | status=%s",
            job_id,
            job["status"]
        )

        raise HTTPException(
            status_code=400,
            detail=(
                f"Job is not ready yet. "
                f"Current status: '{job['status']}'"
            )
        )

    logger.info(
        "result_request | job=%s | result=returned",
        job_id
    )

    return Response(
        content=job["result"],
        media_type="text/plain"
    )