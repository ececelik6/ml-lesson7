import hashlib
import json
import logging
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
WEIGHTS = ROOT / "weights"
SIZES = (224, 256, 384, 512)
BATCHES = (1, 2, 4, 8, 16, 32, 64)
SEED = 42
THREADS = 4
OPSET = 17
ATOL = 1e-4
RTOL = 1e-4


def init_logging():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


def checkpoint_path(size):
    return WEIGHTS / f"best_resnet18_{size}.pth"


def onnx_path(size):
    return WEIGHTS / f"resnet18_{size}.onnx"

