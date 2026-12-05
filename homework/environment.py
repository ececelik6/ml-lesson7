import argparse
import contextlib
import importlib
import io
import logging
import os
import platform
import shutil
import subprocess
import sys
import time

from common import RESULTS, init_logging, onnx_path, write_json


def query(command, timeout=8):
    """Возвращает наблюдавшийся вывод внешней системной утилиты."""
    try:
        process = subprocess.run(command, capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"code": None, "output": str(error)}
    raw = process.stdout + process.stderr
    encoding = "utf-16-le" if b"\x00" in raw[:100] else "utf-8"
    return {"code": process.returncode, "output": raw.decode(encoding, errors="replace").strip()}


def cpu_name():
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if sys.platform.startswith("linux"):
        result = query(["lscpu"])
        for line in result["output"].splitlines():
            if line.startswith("Model name:"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def package(name):
    """Фиксирует результат фактического импорта, а не только наличие файла."""
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            module = importlib.import_module(name)
        return module, {"version": str(getattr(module, "__version__", "unknown")), "imported": True}
    except Exception as error:
        # Загрузчики Windows-пакетов могут выбрасывать обычный Exception при отсутствии DLL.
        return None, {"imported": False, "reason": str(error).splitlines()[0]}


def collect():
    import torch

    packages = {}
    runtime = None
    for name in ("torchvision", "onnx", "onnxruntime", "torch_tensorrt", "tensorrt"):
        module, status = package(name)
        packages[name] = status
        if name == "onnxruntime":
            runtime = module
    available = torch.cuda.is_available()
    return {
        "os": platform.platform(), "architecture": platform.machine(), "cpu": cpu_name(),
        "logical_cpu_count": os.cpu_count(), "python": platform.python_version(),
        "pytorch": str(torch.__version__), "pytorch_cuda_build": torch.version.cuda,
        "pytorch_cuda_available": available, "pytorch_gpu": torch.cuda.get_device_name(0) if available else None,
        "ort_available_providers": runtime.get_available_providers() if runtime else [],
        "packages": packages, "cuda_toolkit_path": os.environ.get("CUDA_PATH"),
        "nvcc": query(["nvcc", "--version"]) if shutil.which("nvcc") else None,
        "nvidia_smi": query(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                             "--format=csv,noheader,nounits"]),
        "nvidia_smi_header": query(["nvidia-smi"]),
        "wsl": query(["wsl.exe", "--list", "--verbose"]) if sys.platform == "win32" else None,
    }


def probe_cuda():
    """Проверяет DLL и CUDA-провайдер на уже экспортированном графе."""
    libraries = {}
    if sys.platform == "win32":
        import ctypes

        for name in ("nvcuda.dll", "cudart64_13.dll", "cublasLt64_13.dll",
                     "cudnn64_9.dll", "nvinfer_11.dll"):
            try:
                ctypes.WinDLL(name)
                libraries[name] = True
            except OSError as error:
                libraries[name] = str(error)
    runtime, status = package("onnxruntime")
    result = {"dll": libraries, "onnxruntime": status, "executed": False}
    if runtime is None or "CUDAExecutionProvider" not in runtime.get_available_providers():
        return {**result, "reason": "Провайдер CUDA отсутствует в импортированной сборке."}
    try:
        import numpy as np

        if hasattr(runtime, "preload_dlls"):
            runtime.preload_dlls()
        options = runtime.SessionOptions()
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        session = runtime.InferenceSession(str(onnx_path(224)), sess_options=options,
                                           providers=["CUDAExecutionProvider"])
        result["selected_providers"] = session.get_providers()
        if result["selected_providers"][0] != "CUDAExecutionProvider":
            raise RuntimeError("Вместо CUDA выбрана другая среда исполнения.")
        session.disable_fallback()
        logits = session.run(["logits"], {"images": np.zeros((1, 3, 224, 224), np.float32)})[0]
        result["executed"] = logits.shape == (1, 6) and bool(np.isfinite(logits).all())
    except Exception as error:
        result["reason"] = str(error)
    return result


def gpu_samples():
    """Один опрос NVML через nvidia-smi с отметкой времени хоста."""
    result = query(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits"], timeout=3)
    if result["code"] == 0:
        fields = result["output"].splitlines()[0].split(",")
        try:
            return {"monotonic": time.perf_counter(), "utilization_percent": int(fields[0]),
                    "memory_mib": int(fields[1])}
        except (ValueError, IndexError):
            return None
    return None


def main():
    init_logging()
    parser = argparse.ArgumentParser(description="Собирает сведения о среде и доступных библиотеках.")
    parser.add_argument("--label", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--probe-cuda", action="store_true", help="Проверить также DLL и запуск CUDA EP")
    args = parser.parse_args()
    result = collect()
    if args.probe_cuda:
        result["cuda_probe"] = probe_cuda()
        logging.info("Проба ONNX CUDA: %s.", "инференс выполнен" if result["cuda_probe"]["executed"]
                     else result["cuda_probe"].get("reason", "некорректный выход"))
    write_json(RESULTS / f"environment_{args.label}.json", result)
    logging.info("CPU: %s. ОС: %s.", result["cpu"], result["os"])
    logging.info("PyTorch %s, CUDA %s, ONNX Runtime: %s.", result["pytorch"],
                 "доступна" if result["pytorch_cuda_available"] else "недоступна",
                 result["ort_available_providers"])
    logging.info("Torch-TensorRT: %s.", "импортирован" if result["packages"]["torch_tensorrt"]["imported"]
                 else result["packages"]["torch_tensorrt"]["reason"])


if __name__ == "__main__":
    main()

