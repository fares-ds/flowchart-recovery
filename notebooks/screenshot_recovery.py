"""Recover an editable graph from one local flowchart screenshot."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from arrow_tracing import trace_arrows
from head_tracing import trace_from_heads


def _prepare_crop(gray):
    # A dark node may contain light text. Tesseract receives dark ink on white.
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if np.count_nonzero(binary) < binary.size / 2:
        binary = 255 - binary
    h, w = binary.shape
    _, components, stats, _ = cv2.connectedComponentsWithStats(255 - binary)
    for index, (x, y, width, height, area) in enumerate(stats[1:], start=1):
        touches_rim = x <= 1 or y <= 1 or x + width >= w - 1 or y + height >= h - 1
        if touches_rim and (width > 0.65 * w or height > 0.65 * h) and area < 0.32 * w * h:
            binary[components == index] = 255
    # Bound memory on large screenshots and enlarge the small print in node crops.
    scale = min(2.0, 2400 / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    scaled = cv2.resize(binary, size, interpolation=cv2.INTER_CUBIC)
    return Image.fromarray(cv2.copyMakeBorder(scaled, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255))


def _read_nodes(image, nodes):
    if not nodes:
        return []
    tesseract = shutil.which('tesseract')
    if tesseract is None:
        raise RuntimeError('Install Tesseract 5 with English language data and add it to PATH.')
    gray = np.asarray(image.convert('L'))
    # A multipage TSV keeps each reading attached to its own box, even for blank pages.
    with TemporaryDirectory(prefix='flowchart-ocr-') as folder:
        files = []
        for i, node in enumerate(nodes):
            l, t, r, b = node['box']
            if not (0 <= l < r <= image.width and 0 <= t < b <= image.height):
                raise ValueError(f"Node {node['id']} has an invalid native-image box.")
            dest = Path(folder) / f'{i}.png'
            _prepare_crop(gray[t:b, l:r]).save(dest)
            files.append(str(dest))
        listing = Path(folder) / 'pages.txt'
        listing.write_text('\n'.join(files) + '\n', encoding='utf-8')
        result = subprocess.run(
            [tesseract, str(listing), 'stdout', '-l', 'eng', '--psm', '6', '--dpi', '300', 'tsv'],
            capture_output=True, text=True, encoding='utf-8',
        )
    if result.returncode:
        raise RuntimeError(f'Tesseract failed: {result.stderr.strip()}')
    lines = [{} for _ in nodes]
    for row in csv.DictReader(StringIO(result.stdout), delimiter='\t', quoting=csv.QUOTE_NONE):
        word = row['text'].strip()
        if row['level'] == '5' and word:
            page = int(row['page_num']) - 1
            line = (row['block_num'], row['par_num'], row['line_num'])
            lines[page].setdefault(line, []).append(word)
    return ['\n'.join(' '.join(words) for words in page.values()) for page in lines]


def recover(image_path, detections=None, *, detector='geometry', tracer=None):
    """Recover nodes and directed edges using only screenshot pixels.

    Pass detections from the corresponding automatic detector to reuse a batch
    inference run. Coordinates refer to the original image and boxes are half-open.
    """
    image_path = Path(image_path)
    if detector not in ('geometry', 'fork-geometry', 'yolo'):
        raise ValueError(f'Unknown detector: {detector}')
    if tracer is not None and (detector == 'yolo' or tracer not in ('ports', 'connectors')):
        raise ValueError('Use the ports or connectors tracer with a geometry detector.')
    image_hash = sha256(image_path.read_bytes()).hexdigest()
    if detections is None:
        if detector == 'geometry':
            from screenshot_geometry import detect_geometry
            detections = detect_geometry(image_path)
        elif detector == 'fork-geometry':
            from fork_geometry import detect_fork_geometry
            detections = detect_fork_geometry(image_path)
        else:
            from screenshot_detector import detect_image
            detections = detect_image(image_path)
    if detections.get('image_sha256', image_hash) != image_hash:
        raise ValueError('Cached detections belong to a different image.')

    with Image.open(image_path) as original:
        foreground = original.convert('RGBA')
        white = Image.new('RGBA', foreground.size, 'white')
        white.alpha_composite(foreground)
        image = white.convert('RGB')
    nodes = [dict(node) for node in detections['nodes']]
    if len({node['id'] for node in nodes}) != len(nodes):
        raise ValueError('Detected node IDs must be unique.')
    readings = _read_nodes(image, nodes)
    for node, text in zip(nodes, readings, strict=True):
        node.update(ocr_text=text, label=' '.join(text.split()))
    boxes = [dict(id=node['id'], box=node['box']) for node in nodes]
    if detector != 'yolo':
        if tracer == 'connectors' or (tracer is None and detector == 'fork-geometry'):
            from connector_tracing import trace_connectors
            trace, tracer_name = trace_connectors, 'opencv_connectors'
        else:
            trace, tracer_name = trace_arrows, 'opencv_node_ports'
        routes = trace(image_path, boxes) if boxes else {}
        edges = [dict(source=src, target=dst, path=p) for (src, dst), p in routes.items()]
    else:
        edges = trace_from_heads(image_path, boxes, detections['heads'])
        tracer_name = 'backward_from_detected_heads'
    for edge in edges:
        # Store the same polyline with redundant collinear pixels removed.
        path = np.asarray(edge['path'], dtype=np.int32)
        edge['path'] = cv2.approxPolyDP(path, 0.0, False).reshape(-1, 2).tolist()
        edge['label'] = ''
    return dict(image=dict(sha256=image_hash, width=image.width, height=image.height),
                methods=dict(detector=detector, tracer=tracer_name, ocr='tesseract_eng_psm6'),
                nodes=nodes, edges=edges)


def to_mermaid(graph):
    """Render a flowchart with distinct Mermaid IDs, including duplicate or blank OCR labels."""
    lines = ['flowchart TD']
    ids = {node['id']: f'n{i}' for i, node in enumerate(graph['nodes'], start=1)}
    shapes = {'decision': ('{', '}'), 'terminator': ('([', '])')}
    for node in graph['nodes']:
        mermaid_id = ids[node['id']]
        value = ' '.join(node['label'].split()) or mermaid_id
        # Decimal entity codes keep OCR text literal inside quoted Mermaid labels.
        text = ''.join(f'#{ord(ch)};' if ch in '"#&<>`[]{}|\\%' else ch for ch in value)
        left, right = shapes.get(node.get('kind'), ('[', ']'))
        lines.append(f'    {mermaid_id}{left}"{text}"{right}')
    for edge in graph['edges']:
        lines.append(f"    {ids[edge['source']]} --> {ids[edge['target']]}")
    return '\n'.join(lines) + '\n'


def export(graph, output_dir, stem):
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    files = [(directory / f'{stem}.json', json.dumps(graph, indent=2, ensure_ascii=False) + '\n'),
             (directory / f'{stem}.mmd', to_mermaid(graph))]
    for path, text in files:
        with NamedTemporaryFile(mode='w', dir=directory, encoding='utf-8', delete=False) as tmp:
            tmp.write(text)
        Path(tmp.name).replace(path)
    return [path for path, _ in files]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--detector', choices=('geometry', 'fork-geometry', 'yolo'), default='geometry',
                        help='Choose node detection. fork-geometry includes notebook 07 connector tracing by default.')
    parser.add_argument('--tracer', choices=('ports', 'connectors'),
                        help='Choose the arrow tracer when using either geometry detector.')
    parser.add_argument('--output-dir', type=Path,
                        help='Output folder; defaults to <image-stem>-recovered next to the image.')
    args = parser.parse_args()
    try:
        graph = recover(args.image, detector=args.detector, tracer=args.tracer)
        directory = args.output_dir or args.image.with_name(args.image.stem + '-recovered')
        paths = export(graph, directory, args.image.stem)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'{exc}\n')
    print(f"Recovered {len(graph['nodes'])} nodes and {len(graph['edges'])} directed edges.")
    for path in paths:
        print(path)


if __name__ == '__main__':
    main()
