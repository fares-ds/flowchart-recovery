"""Local OCR availability and a lazily loaded notebook 09 GLM crop reader."""
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Lock


# Keep the capability check independent of torch and of the frozen study workers.
MODEL = 'zai-org/GLM-OCR'
REVISION = 'ca5d8b3e287e52589e37c28385d9655ee4372f9d'
_SNAPSHOT_FILES = ('config.json', 'generation_config.json', 'model.safetensors',
                   'preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json',
                   'chat_template.jinja')
_GLM_LOCK = Lock()
_loaded_glm = None


class OCRUnavailable(RuntimeError):
    """The selected local engine or its required data could not be loaded."""


def _glm_snapshot():
    missing = [name for name in ('torch', 'torchvision', 'transformers', 'huggingface_hub')
               if find_spec(name) is None]
    if missing:
        raise OCRUnavailable('Install the GLM-OCR dependencies in this Python environment '
                             f'from notebooks/ocr_engines/requirements-vlm.txt. Missing {", ".join(missing)}.')
    try:
        from huggingface_hub import snapshot_download
        snapshot = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
        if all((snapshot / file).is_file() for file in _SNAPSHOT_FILES):
            return snapshot
    except (OSError, ValueError, ImportError):
        pass
    raise OCRUnavailable(f'Cache the complete {MODEL} checkpoint at revision {REVISION} '
                         'in the local Hugging Face cache.')


def _tesseract_status():
    exe = shutil.which('tesseract')
    if exe:
        try:
            result = subprocess.run([exe, '--list-langs'], capture_output=True, text=True, timeout=3)
            if result.returncode == 0 and 'eng' in result.stdout.splitlines():
                return dict(available=True, device='cpu', detail='English language data installed. Runs on CPU.')
        except (OSError, subprocess.TimeoutExpired):
            pass
    return dict(available=False, device=None,
                detail='Install Tesseract 5 with English language data and add it to PATH.')


def ocr_capabilities():
    """Inspect executable, English data and pinned local model files without loading model weights."""
    if _loaded_glm is not None:
        device = _loaded_glm[2].device.type
        glm = dict(available=True, device=device, detail=f'Local model loaded on {device}.')
    else:
        try:
            _glm_snapshot()
        except OCRUnavailable as exc:
            glm = dict(available=False, device=None, detail=str(exc))
        else:
            glm = dict(available=True, device=None, detail='Pinned model cached locally. Uses CUDA, Apple MPS or CPU.')
    engines = dict(glm=glm, tesseract=_tesseract_status())
    default = next((name for name, status in engines.items() if status['available']), None)
    return dict(default_ocr=default, engines=engines)


def _load_glm():
    snapshot = _glm_snapshot()
    # The original CLI worker uses a sibling import. Reuse its frozen recognition
    # function so live crops keep exactly its prompt, decoding and token budget.
    worker_dir = str(Path(__file__).resolve().parent / 'ocr_engines')
    if worker_dir not in sys.path:
        sys.path.append(worker_dir)
    try:
        from ocr_engines import crop_worker
        torch = crop_worker.torch
        if torch.cuda.is_available():
            device = 'cuda'
        elif torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
        dtype = torch.float32 if device == 'cpu' else torch.bfloat16
        processor = crop_worker.AutoProcessor.from_pretrained(snapshot, local_files_only=True)
        processor.image_processor.size['longest_edge'] = crop_worker.MAX_PIXELS
        model = crop_worker.AutoModelForImageTextToText.from_pretrained(
            snapshot, local_files_only=True, dtype=dtype, attn_implementation='sdpa',
        ).to(device).eval()
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
        raise OCRUnavailable('Could not load the local GLM-OCR runtime. Check the pinned dependencies, '
                             'cached weights and available memory.') from exc
    return crop_worker, processor, model


def read_glm_crops(paths):
    """Read prepared local PNGs in order. Share one model and serialize GPU access."""
    global _loaded_glm
    if not paths:
        return []
    with _GLM_LOCK:
        if _loaded_glm is None:
            _loaded_glm = _load_glm()
        worker, processor, model = _loaded_glm
        with worker.torch.inference_mode():
            return [worker.recognize(processor, model, path)['text'] for path in paths]
