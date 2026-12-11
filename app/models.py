import os
import shutil
from pathlib import Path
from threading import Lock

import torch
from transformers import (
    AutoTokenizer,
    StoppingCriteria,
    Mistral3ForConditionalGeneration,
)
from huggingface_hub import snapshot_download

# MODEL CONFIGURATION
REPO_ID = os.environ.get("REPO_ID")
BASE_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCAL_MODEL_DIR = Path("/models")  

# Files that must exist before we consider the local model complete.
REQUIRED_MODEL_FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
]

# GLOBAL GENERATION LOCK
generation_lock = Lock()

# GLOBAL MODEL INSTANCES
_tokenizer = None
_model = None


# MODEL FILE MANAGEMENT
def model_is_available_locally() -> bool:
    """
    Check whether the complete local model repository appears
    to be available.

    Returns:
        True  -> all required files exist
        False -> at least one required file is missing
    """
    if not LOCAL_MODEL_DIR.is_dir():
        print(f"Model directory '{LOCAL_MODEL_DIR}' does not exist.")
        return False

    for filename in REQUIRED_MODEL_FILES:
        file_path = LOCAL_MODEL_DIR / filename

        if not file_path.is_file():
            print(f"Required file missing: {filename}")
            return False

        # A zero-byte file means incomplete download
        if file_path.stat().st_size == 0:
            print(f"Required file is empty: {filename}")
            return False

    print("All required model files found locally.")
    return True


def download_model_to_local_directory() -> None:
    """
    Download the Hugging Face model repository directly into
    the LOCAL_MODEL_DIR.

    This directory is bind-mounted to ./models on the host,
    so the downloaded model persists outside the container.
    """
    print("⚠️ Model files were not found locally. Internet access is required for the initial download.")

    # Create parent directory if it doesn't exist
    LOCAL_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)

    # Use a temporary download cache OUTSIDE the permanent model directory.
    # This prevents us from keeping a second permanent model copy in ~/.cache/huggingface.
    temporary_cache = Path("/tmp/huggingface-download-cache")

    try:
        # Clean up any existing temporary cache
        if temporary_cache.exists():
            shutil.rmtree(temporary_cache)

        temporary_cache.mkdir(parents=True, exist_ok=True)

        print("Downloading model to the host-mounted models directory...")

        # Download directly to LOCAL_MODEL_DIR using snapshot_download
        snapshot_download(
            repo_id=REPO_ID,
            local_dir=str(LOCAL_MODEL_DIR),
            cache_dir=str(temporary_cache),
            token=os.getenv("HF_TOKEN"),
        )

        # Verify the download before allowing the application to continue
        if not model_is_available_locally():
            raise RuntimeError(
                "The model download completed, but one or more "
                "required model files are missing."
            )

        print("✅ Model downloaded successfully to the local models directory.")

    except Exception as e:
        print(f"❌ Error downloading model: {e}")
        raise

    finally:
        # Clean up temporary cache
        if temporary_cache.exists():
            shutil.rmtree(temporary_cache, ignore_errors=True)
            print("Temporary cache cleaned up.")


def ensure_model_available() -> str:
    """
    Ensure the model exists locally.

    Returns:
        "local"      -> model was already available locally
        "downloaded" -> model had to be downloaded
    """
    if model_is_available_locally():
        print("📦 Model source: local files (no Internet download required).")
        return "local"

    download_model_to_local_directory()

    print("✅ Model source: downloaded from Hugging Face and stored locally.")
    return "downloaded"


def get_model_and_tokenizer():
    """
    Load the tokenizer and model.

    The model is always loaded from LOCAL_MODEL_DIR.

    Internet is used only if the model does not already exist
    locally. Once downloaded, subsequent loads are completely
    local.
    """
    global _tokenizer, _model

    if _model is None or _tokenizer is None:
        # Ensure model is available locally
        ensure_model_available()

        print("Loading model into GPU memory...")

        try:
            _tokenizer = AutoTokenizer.from_pretrained(
                str(LOCAL_MODEL_DIR),
                fix_mistral_regex=True,
                local_files_only=True,
            )

            _model = Mistral3ForConditionalGeneration.from_pretrained(
                str(LOCAL_MODEL_DIR),
                device_map="auto",
                local_files_only=True,
            )

            print("✅ Model loaded into VRAM successfully.")

        except Exception as e:
            print(f"❌ Error loading model from local directory: {e}")
            raise

    return _tokenizer, _model


# VRAM SAFETY STOPPING CRITERIA
class VRAMSafetyStoppingCriteria(StoppingCriteria):
    """
    Stop generation if GPU memory usage reaches the configured
    safety threshold.
    """

    def __init__(self, memory_threshold_percent=0.95, device=0):
        super().__init__()
        self.memory_threshold_percent = memory_threshold_percent
        self.device = device
        if torch.cuda.is_available():
            _, self.total_memory = torch.cuda.mem_get_info(self.device)
        else:
            self.total_memory = None

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        if not torch.cuda.is_available():
            return False

        free_memory, _ = torch.cuda.mem_get_info(self.device)
        used_memory = self.total_memory - free_memory
        current_usage_ratio = used_memory / self.total_memory

        if current_usage_ratio >= self.memory_threshold_percent:
            print(f"\n[Warning] VRAM usage reached {current_usage_ratio * 100:.1f}%. Stopping generation.")
            return True
        return False


# CANCELLATION STOPPING CRITERIA (Optional - for async cancellation)
class CancellationStoppingCriteria(StoppingCriteria):
    """
    Stop generation when the associated cancellation Event has been set.
    """

    def __init__(self, cancel_event):
        super().__init__()
        self.cancel_event = cancel_event

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return self.cancel_event.is_set()