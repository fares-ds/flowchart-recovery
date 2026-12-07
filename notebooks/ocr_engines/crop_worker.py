"""Read notebook 09's fixed PNG crops with the locally cached GLM-OCR model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from filelock import FileLock
from huggingface_hub import snapshot_download
import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoProcessor

from glm_worker import MAX_PIXELS, MODEL, PROMPT, REVISION


DATA = Path(__file__).resolve().parents[2] / 'data' / 'crop-ocr-study'
TOKEN_CAP = 64


def publish(path, result):
    with NamedTemporaryFile(dir=path.parent, mode='w', encoding='utf-8', delete=False) as tmp:
        json.dump(result, tmp, ensure_ascii=False, separators=(',', ':'))
        tmp.write('\n')
    Path(tmp.name).replace(path)


def recognize(processor, model, image_path):
    messages = [{'role': 'user', 'content': [
        {'type': 'image', 'url': str(image_path.resolve())},
        {'type': 'text', 'text': PROMPT}]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors='pt').to(model.device)
    inputs.pop('token_type_ids', None)
    output = model.generate(**inputs, do_sample=False, max_new_tokens=TOKEN_CAP)
    tokens = output[0, inputs['input_ids'].shape[1]:].tolist()
    stop = model.generation_config.eos_token_id
    stop = stop if isinstance(stop, list) else [stop]
    return dict(text=processor.decode(tokens, skip_special_tokens=True), generated_tokens=len(tokens),
                truncated=len(tokens) == TOKEN_CAP and tokens[-1] not in stop)


def run(manifest_path, result_path, device):
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    dtype = torch.float32 if device == 'cpu' else torch.bfloat16
    settings = dict(model=MODEL, revision=REVISION, prompt=PROMPT, max_new_tokens=TOKEN_CAP,
                    max_pixels=MAX_PIXELS, do_sample=False, attention='sdpa', dtype=str(dtype),
                    device=device, torch=torch.__version__, transformers=transformers.__version__,
                    worker_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    header = dict(engine='glm', split=manifest['split'], manifest_sha256=sha256(manifest_bytes).hexdigest(),
                  settings=settings)
    result = json.loads(result_path.read_text()) if result_path.exists() else dict(header, predictions={})
    if any(result.get(k) != v for k, v in header.items()):
        raise ValueError(f'{result_path} was produced with another manifest or settings; choose a new output path.')
    pending = []
    for diagram in manifest['diagrams']:
        readings = result['predictions'].setdefault(diagram['id'], {})
        for node in diagram['nodes']:
            path = manifest_path.parent / node['crop']
            checksum = sha256(path.read_bytes()).hexdigest()
            if checksum != node['crop_sha256']:
                raise ValueError(f'Changed crop: {path}')
            if node['id'] not in readings:
                pending.append((diagram['id'], node['id'], path, checksum))
            elif readings[node['id']]['crop_sha256'] != checksum:
                raise ValueError(f'Cached reading does not match {path}')
    if not pending:
        publish(result_path, result)
        return

    # Resolve the immutable revision from the local cache. Only cropped PNG pixels and
    # the transcription prompt enter the model; reference text never enters inference.
    snapshot = snapshot_download(repo_id=MODEL, revision=REVISION, local_files_only=True)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    processor.image_processor.size['longest_edge'] = MAX_PIXELS
    model = AutoModelForImageTextToText.from_pretrained(snapshot, local_files_only=True, dtype=dtype,
                                                        attn_implementation='sdpa').to(device).eval()
    print(f'{device}: {len(pending)} pending local crops', flush=True)
    with torch.inference_mode():
        for i, (diagram_id, node_id, path, checksum) in enumerate(pending, start=1):
            start = perf_counter()
            reading = recognize(processor, model, path)
            reading.update(crop_sha256=checksum, seconds=round(perf_counter() - start, 4))
            result['predictions'][diagram_id][node_id] = reading
            publish(result_path, result)
            if i % 20 == 0 or i == len(pending):
                print(f'{i}/{len(pending)} crops complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', required=True, help='Split name used by the fixed-crop manifest.')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'])
    args = parser.parse_args()
    device = args.device or ('cuda' if torch.cuda.is_available() else
                             'mps' if torch.backends.mps.is_available() else 'cpu')
    output = args.output or args.data / f'{args.split}-glm.json'
    # Lock the destination in the system temp directory so parallel CLI invocations
    # cannot overwrite another worker's per-crop checkpoints.
    from tempfile import gettempdir
    lock = Path(gettempdir()) / ('glm-crop-' + sha256(str(output.resolve()).encode()).hexdigest() + '.lock')
    with FileLock(str(lock)):
        run(args.data / f'{args.split}-manifest.json', output, device)
