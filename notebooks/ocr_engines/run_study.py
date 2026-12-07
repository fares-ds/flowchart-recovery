"""Run one local OCR engine on a fixed FlowGen study split, resuming from disk."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ocr_baseline import predict, prepare_image

STUDY = HERE.parents[1] / "data" / "flowgen-study"
RESULTS = HERE / "results" / "study"
WORKERS = {"easyocr": "easyocr_worker.py", "ppocr": "paddle_worker.py",
           "glm": "glm_worker.py", "paddle_vl": "paddle_vl_worker.py"}
BATCH_SIZES = {"tesseract": 1, "easyocr": 12, "ppocr": 12, "glm": 3, "paddle_vl": 1}


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    temporary.replace(path)


@contextmanager
def run_lock(cache, split, engine):
    # A lock on the output JSON itself would be lost on its first atomic replacement.
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / f".{split}-{engine}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another {engine} run owns the {split} checkpoint.")
        yield


def diagnostics(stderr):
    for line in stderr.splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            yield value


def worker_batch(samples, engine, worker_python, model_dir):
    with tempfile.TemporaryDirectory(prefix="flowgen-inputs-") as folder:
        # The upstream partitions reuse basenames. Only these temporary names reach the worker.
        paths = [Path(folder) / f"page_{i}.png" for i in range(len(samples))]
        for sample, path in zip(samples, paths):
            prepare_image(STUDY / "cache" / sample["image"]).save(path)

        command = [worker_python, str(HERE / WORKERS[engine])]
        if model_dir:
            command.extend(["--model-dir", str(model_dir)])
        completed = subprocess.run([*command, *map(str, paths)], capture_output=True, text=True)
        logs = list(diagnostics(completed.stderr))
        if completed.returncode:
            message = completed.stderr.strip().splitlines()
            detail = next((line.strip() for line in reversed(message) if "Error:" in line),
                          message[-1] if message else f"worker exit {completed.returncode}")
            if not any("model_load_seconds" in row for row in logs):
                raise RuntimeError(f"{engine} failed during startup: {detail}\n{completed.stderr[-1500:]}")
            if len(samples) > 1:
                # A failed batch has no complete stdout. Isolate the failing page and keep its peers.
                for sample in samples:
                    yield from worker_batch([sample], engine, worker_python, model_dir)
            else:
                yield samples[0], {"status": "error", "error": detail[:1000],
                                   "items": [], "reached_token_limit": None, "truncated": None}
            return

        outputs = json.loads(completed.stdout)
        if set(outputs) != {path.name for path in paths}:
            raise ValueError(f"{engine} returned the wrong set of image names")
        stats = {entry["image"]: entry for entry in logs if "image" in entry}
        for sample, path in zip(samples, paths):
            items = outputs[path.name]
            if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
                raise ValueError(f"{engine} returned malformed text items for {sample['id']}")
            timing = stats[path.name]
            record = {"status": "ok", "items": items, "seconds": timing["seconds"],
                      "reached_token_limit": timing.get("reached_token_limit"), "truncated": timing.get("truncated")}
            if "generated_tokens" in timing:
                record["generated_tokens"] = timing["generated_tokens"]
            yield sample, record


def tesseract_batch(samples):
    for sample in samples:
        started = perf_counter()
        try:
            graph = predict(STUDY / "cache" / sample["image"])
        except RuntimeError as exc:
            yield sample, {"status": "error", "error": str(exc)[:1000], "items": [],
                           "reached_token_limit": None, "truncated": None}
            continue
        yield sample, {"status": "ok", "graph": graph, "items": [n["label"] for n in graph["nodes"]],
                       "seconds": round(perf_counter() - started, 3), "reached_token_limit": None, "truncated": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=BATCH_SIZES, required=True)
    parser.add_argument("--split", choices=("exploration", "heldout"), required=True)
    parser.add_argument("--worker-python", default=sys.executable, help="Python with the chosen engine installed")
    parser.add_argument("--model-dir", type=Path, help="Optional CPU engine weight directory")
    parser.add_argument("--limit", type=int, help="Process at most this many pending diagrams")
    parser.add_argument("--retry-errors", action="store_true", help="Also retry recorded inference failures")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.model_dir and args.engine not in ("ppocr", "easyocr"):
        parser.error("--model-dir applies to ppocr and easyocr")
    if args.engine == "tesseract":
        subprocess.run(["tesseract", "--version"], check=True, stdout=subprocess.DEVNULL)

    manifest = STUDY / "manifest.json"
    samples = [s for s in json.loads(manifest.read_text())["samples"] if s["split"] == args.split]
    if not samples or len(samples) != len({s["id"] for s in samples}):
        raise ValueError("Empty study split or duplicate sample ID")
    folder = RESULTS / args.split
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{args.engine}.json"

    with run_lock(STUDY / "cache", args.split, args.engine):
        # Bind resumable results to the exact sample and prediction code.
        inputs = [manifest, HERE.parent / "ocr_baseline.py"]
        if args.engine in WORKERS:
            inputs.append(HERE / WORKERS[args.engine])
        signature = {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs}
        metadata = folder / f"{args.engine}.metadata.json"
        if metadata.exists() and json.loads(metadata.read_text()) != signature:
            raise SystemExit("Manifest or inference code changed. Archive the earlier results and metadata before rerunning.")
        if not metadata.exists():
            if output.exists():
                raise ValueError(f"Missing run metadata for {output}")
            save_json(metadata, signature)
        records = json.loads(output.read_text()) if output.exists() else {}
        if records.keys() - {s["id"] for s in samples}:
            raise ValueError("Checkpoint contains IDs outside this split")
        pending = [s for s in samples if s["id"] not in records or
                   (args.retry_errors and records[s["id"]]["status"] == "error")]
        pending = pending[:args.limit]
        batch_size = BATCH_SIZES[args.engine]
        for i in range(0, len(pending), batch_size):
            batch = pending[i:i + batch_size]
            for sample in batch:
                image = STUDY / "cache" / sample["image"]
                if sha256(image.read_bytes()).hexdigest() != sample["image_sha256"]:
                    raise ValueError(f"Image failed checksum: {sample['id']}")
            if args.engine == "tesseract":
                predictions = tesseract_batch(batch)
            else:
                predictions = worker_batch(batch, args.engine, args.worker_python, args.model_dir)
            for sample, record in predictions:
                records[sample["id"]] = record
                save_json(output, records)
                print(f"{args.engine} {args.split} {len(records)}/{len(samples)} {sample['id']} {record['status']}", flush=True)
        print(f"{output}: {len(records)}/{len(samples)} recorded, "
              f"{sum(r['status'] == 'error' for r in records.values())} errors")


if __name__ == "__main__":
    main()
