"""Image-only baseline for clean English flowcharts, using Pillow and Tesseract 5."""

import csv
import io
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps


def prepare_image(image_path: Path) -> Image.Image:
    """Return the grayscale input shared by the OCR experiments."""
    with Image.open(image_path) as source:
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
    gray = Image.new("L", rgba.size, color=255)
    gray.paste(rgba.convert("L"), mask=rgba.getchannel("A"))

    # Enlarge small labels up to 2x and cap the longest side at 2400 pixels.
    scale = min(2.0, 2400 / max(gray.size))
    size = tuple(max(1, round(length * scale)) for length in gray.size)
    return gray.resize(size, Image.Resampling.LANCZOS) if size != gray.size else gray


def predict(image_path: Path) -> dict:
    """Read sparse text blocks and connect them in top-to-bottom reading order.

    One OCR block becomes one node. Lines within a block are joined with
    newlines, and separate blocks with the same label keep separate IDs.
    Tesseract may split a multiline node or read an arrow caption as a node.
    The chain assumes reading order and does not inspect arrows.
    """
    executable = shutil.which("tesseract")
    if executable is None:
        raise RuntimeError("Install Tesseract 5 with English language data and add it to PATH.")
    image = prepare_image(image_path)
    png = io.BytesIO()
    image.save(png, format="PNG")
    result = subprocess.run(
        [executable, "stdin", "stdout", "-l", "eng", "--psm", "11", "--dpi", "300", "tsv"],
        input=png.getvalue(), capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(f"Tesseract OCR failed: {result.stderr.decode(errors='replace').strip()}")

    rows = csv.DictReader(
        io.StringIO(result.stdout.decode("utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE
    )
    blocks = defaultdict(dict)
    positions = {}
    for row in rows:
        word = row["text"].strip()
        if row["level"] != "5" or not word:
            continue
        block = row["block_num"]
        line = (row["par_num"], row["line_num"])
        blocks[block].setdefault(line, []).append(word)
        top, left = int(row["top"]), int(row["left"])
        old_top, old_left = positions.get(block, (top, left))
        positions[block] = (min(old_top, top), min(old_left, left))

    nodes = []
    for block in sorted(blocks, key=positions.__getitem__):
        label = "\n".join(" ".join(words) for words in blocks[block].values())
        nodes.append({"id": f"n{len(nodes)}", "label": label})
    edges = [
        {"source": first["id"], "target": second["id"], "label": ""}
        for first, second in zip(nodes, nodes[1:])
    ]
    return {"nodes": nodes, "edges": edges}
