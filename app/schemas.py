"""API types for the graph produced by the notebook recovery pipeline."""
from typing import Literal

from typing_extensions import NotRequired, TypedDict

Engine = Literal['glm', 'tesseract', 'ppocr', 'easyocr']


class EngineStatus(TypedDict):
    name: NotRequired[str]
    available: bool
    detail: str
    device: NotRequired[str | None]


class Capabilities(TypedDict):
    default_ocr: Engine | None
    engines: dict[Engine, EngineStatus]


class Screenshot(TypedDict):
    width: int
    height: int
    sha256: str


class Methods(TypedDict):
    detector: str
    tracer: str
    ocr: str


class Node(TypedDict):
    id: str
    kind: str
    box: tuple[int, int, int, int]
    ocr_text: str
    label: str


class Edge(TypedDict):
    source: str
    target: str
    path: list[tuple[int, int]]
    label: str


class Graph(TypedDict):
    image: Screenshot
    methods: Methods
    nodes: list[Node]
    edges: list[Edge]


class Recovery(TypedDict):
    graph: Graph
    mermaid: str
