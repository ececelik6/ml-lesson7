import argparse
import os
import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime"


def main():
    """Запускает сценарий в изолированном GPU-окружении проекта."""
    parser = argparse.ArgumentParser(description="Запускает сценарий урока в локальной CUDA-среде.")
    parser.add_argument("script", choices=("environment", "gpu_smoke", "compile_trt", "benchmark", "plot_results",
                                          "check_homework"))
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    packages = [RUNTIME / name for name in
                ("torch-gpu", "trt-libs", "trt-small", "ort-gpu", "cpu-deps")]
    sys.path[:0] = [str(directory) for directory in packages if directory.is_dir()]
    handles = []
    if sys.platform == "win32":
        dll_paths = {path.parent for path in (RUNTIME / "trt-libs").rglob("nvinfer_11.dll")}
        dll_paths.update(path for path in (RUNTIME / "torch-gpu" / "torch" / "lib",
                                          RUNTIME / "trt-small" / "bin") if path.is_dir())
        paths = sorted(map(str, dll_paths))
        os.environ["PATH"] = os.pathsep.join([*paths, os.environ.get("PATH", "")])
        handles = [os.add_dll_directory(path) for path in paths]
    script = Path(__file__).with_name(f"{args.script}.py")
    sys.argv = [str(script), *args.arguments]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        for handle in handles:
            handle.close()


if __name__ == "__main__":
    main()
