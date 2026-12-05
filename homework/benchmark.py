import argparse
import hashlib
import logging
import math
import random
import threading
import time
from statistics import mean, pstdev

import numpy as np
import onnxruntime as ort
import torch

from common import (BATCHES, RESULTS, SEED, SIZES, THREADS, WEIGHTS, checkpoint_path, init_logging,
                    onnx_path, read_json, sha256, write_json)
from environment import gpu_samples, query
from export_onnx import comparison, cpu_session, options
from model_data import HeroDataset, load_checkpoint


WARMUPS = 3
REPEATS = 20
GPU_SAMPLE_SECONDS = 1.25
CPU_BACKENDS = ("pytorch", "onnxruntime")
GPU_BACKENDS = ("pytorch", "onnxruntime", "torch_tensorrt")


def load_trt_engine(path):
    """Загружает план TensorRT и восстанавливает привязки входа и выхода."""
    from torch_tensorrt.dynamo.runtime import TorchTensorRTModule

    state = torch.load(path, map_location="cpu", weights_only=True)
    return TorchTensorRTModule(state["plan"], state["inputs"], state["outputs"])


def summarize(raw, batch):
    """Отбрасывает floor(N/10) измерений с каждого края отсортированного ряда."""
    ordered = sorted(raw)
    trim = len(ordered) // 10
    kept = ordered[trim:len(ordered) - trim]
    delay = mean(kept)
    return {"trim_each_tail": trim, "kept_count": len(kept), "batch_ms": delay,
            "std_ms": pstdev(kept), "image_ms": delay / batch, "fps": 1000 * batch / delay}


def mac_count(model, sample):
    """Считает умножения с накоплением только для Conv2d и Linear."""
    operations = 0

    def add(layer, inputs, output):
        nonlocal operations
        if isinstance(layer, torch.nn.Conv2d):
            kernel = math.prod(layer.kernel_size)
            operations += output.numel() * layer.in_channels // layer.groups * kernel
        else:
            operations += output.numel() * layer.in_features

    hooks = [layer.register_forward_hook(add) for layer in model.modules()
             if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear))]
    try:
        model(sample)
    finally:
        for hook in hooks:
            hook.remove()
    return operations


class GPUObserver:
    """Опрос устройства 0 с интервалом примерно 250 мс."""

    def __init__(self, active):
        self.active = active
        self.records = []
        self.end = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self.end.is_set():
            record = gpu_samples()
            if record is not None:
                self.records.append(record)
            self.end.wait(0.25)

    def __enter__(self):
        if self.active:
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.end.set()
        if self.active:
            self.thread.join()

    def between(self, start, end):
        return [row for row in self.records if start <= row["monotonic"] <= end]


def sample_gpu(run, device, monitor):
    """Заполняет окно опроса последовательными инференсами вне замера задержки."""
    if device != "cuda":
        return []
    start = time.perf_counter()
    while time.perf_counter() - start < GPU_SAMPLE_SECONDS:
        run()
        sync(device)
    return monitor.between(start, time.perf_counter())


def fp32_ceiling():
    """Оценивает потолок FP32 для RTX 3050 Laptop 4 ГиБ по максимуму частоты SM."""
    properties = torch.cuda.get_device_properties(0)
    if (properties.name != "NVIDIA GeForce RTX 3050 Laptop GPU"
            or properties.multi_processor_count != 16 or (properties.major, properties.minor) != (8, 6)):
        return None
    clock = query(["nvidia-smi", "-i", "0", "--query-gpu=clocks.max.sm",
                   "--format=csv,noheader,nounits"])
    if clock["code"] != 0 or not clock["output"].isdigit():
        return None
    mhz = int(clock["output"])
    return {"fp32_lanes": 2048, "max_sm_mhz": mhz, "flops_per_fma": 2,
            "tflops_per_second": 2 * 2048 * mhz / 1e6,
            "source": "https://www.nvidia.com/en-gb/geforce/laptops/30-series/"}


class ORTBackend:
    """Подаёт NumPy на CPU и привязывает уже размещённые тензоры на CUDA."""

    def __init__(self, path, device):
        self.device = device
        if device == "cpu":
            self.session = cpu_session(path)
        else:
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            session_options = options()
            session_options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            self.session = ort.InferenceSession(str(path), sess_options=session_options,
                                               providers=[("CUDAExecutionProvider", {"use_tf32": "0"})])
            if self.session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError(f"CUDAExecutionProvider не выбран: {self.session.get_providers()}.")
            self.session.disable_fallback()
        self.providers = self.session.get_providers()

    def bind(self, inputs):
        if self.device == "cpu":
            array = inputs.numpy()
            return lambda: self.session.run(["logits"], {"images": array})[0]
        self.binding = self.session.io_binding()
        self.binding.bind_input("images", "cuda", 0, np.float32, tuple(inputs.shape), inputs.data_ptr())
        self.binding.bind_output("logits", "cuda", 0)
        return self.call_cuda

    def call_cuda(self):
        self.session.run_with_iobinding(self.binding)
        return self.binding.get_outputs()[0]


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def tensor_array(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def skipped_row(base, error):
    text = str(error)
    kind = "out_of_memory" if any(word in text.lower()
           for word in ("out of memory", "bad_alloc", "failed to allocate", "not enough memory")) else "unavailable"
    return {**base, "status": "skipped", "reason_kind": kind, "reason": text}


def measure_size(size, device, monitor):
    model, _ = load_checkpoint(size, device)
    test = HeroDataset("test", size)
    backends = CPU_BACKENDS if device == "cpu" else GPU_BACKENDS
    positions = random.Random(SEED).sample(range(len(test)), max(BATCHES))
    cpu_inputs = torch.stack([test[index][0] for index in positions])
    macs = mac_count(model, cpu_inputs[:1].to(device))
    checkpoint_hash = sha256(checkpoint_path(size))
    prepared, unavailable = {}, {}
    trt_limit = None
    if "onnxruntime" in backends:
        try:
            prepared["onnxruntime"] = ORTBackend(onnx_path(size), device)
        except (RuntimeError, ValueError, OSError) as error:
            unavailable["onnxruntime"] = error
        except Exception as error:
            if not type(error).__module__.startswith("onnxruntime"):
                raise
            unavailable["onnxruntime"] = error
    if "torch_tensorrt" in backends:
        try:
            engine = WEIGHTS / f"resnet18_{size}_trt.pth"
            import torch_tensorrt

            trt_record = read_json(RESULTS / "trt" / f"resnet18_{size}.json")
            if not trt_record["inference_verified"] or trt_record["engine_sha256"] != sha256(engine):
                raise ValueError("Нет проверенного сохранённого движка.")
            trt_limit = trt_record["profile"]["max"]
            prepared["torch_tensorrt"] = load_trt_engine(engine)
        except Exception as error:
            unavailable["torch_tensorrt"] = RuntimeError(str(error).splitlines()[0])
    rows = []
    for batch in BATCHES:
        content = cpu_inputs[:batch].contiguous()
        digest = hashlib.sha256(content.numpy().tobytes()).hexdigest()
        base = {"resolution": size, "batch": batch, "device": device, "precision": "FP32",
                "input_sha256": digest, "input_shape": [batch, 3, size, size],
                "macs_per_image": macs, "flops_per_image": 2 * macs,
                "checkpoint_sha256": checkpoint_hash}
        runners, details, rejected = {}, {}, {}
        try:
            inputs = content.to(device)
            reference = tensor_array(model(inputs))
        except RuntimeError as error:
            rows.extend(skipped_row({**base, "backend": name}, error) for name in backends)
            if device == "cuda":
                torch.cuda.empty_cache()
            continue
        for name in backends:
            row = {**base, "backend": name}
            if name in unavailable:
                rejected[name] = skipped_row(row, unavailable[name])
                continue
            if name == "torch_tensorrt" and batch > trt_limit:
                rejected[name] = {**row, "status": "skipped", "reason_kind": "profile_limit",
                                  "reason": f"Батч выше проверенного максимума профиля {trt_limit}."}
                continue
            try:
                if name == "onnxruntime":
                    backend = prepared[name]
                    run = backend.bind(inputs)
                    row["providers"] = backend.providers
                elif name == "torch_tensorrt":
                    run = lambda: prepared["torch_tensorrt"](inputs)
                else:
                    run = lambda: model(inputs)
                first = tensor_array(run())
                parity = comparison(reference, first)
                if not parity["passed"]:
                    raise ValueError(f"Численное расхождение: {parity}.")
                row["parity"] = parity
                for _ in range(WARMUPS - 1):
                    run()
                sync(device)
                runners[name] = run
                details[name] = row
            except Exception as error:
                if not isinstance(error, (RuntimeError, ValueError, MemoryError)) and not type(error).__module__.startswith("onnxruntime"):
                    raise
                rejected[name] = skipped_row(row, error)
                if device == "cuda":
                    torch.cuda.empty_cache()
        timings = {name: [] for name in runners}
        active = list(runners)
        if active:
            for index in range(REPEATS):
                # Сдвиг списка чередует первый бэкенд между повторами.
                order = (index + BATCHES.index(batch) + SIZES.index(size)) % len(active)
                for name in active[order:] + active[:order]:
                    if name in rejected:
                        continue
                    try:
                        sync(device)
                        begin = time.perf_counter()
                        runners[name]()
                        sync(device)
                        end = time.perf_counter()
                        timings[name].append((end - begin) * 1000)
                    except Exception as error:
                        if not isinstance(error, (RuntimeError, ValueError, MemoryError)) and not type(error).__module__.startswith("onnxruntime"):
                            raise
                        rejected[name] = skipped_row(details[name], error)
                        if device == "cuda":
                            torch.cuda.empty_cache()
        for name in backends:
            if name in rejected:
                logging.info("%s %d×%d, батч %d: пропущен (%s).", name, size, size, batch,
                             rejected[name]["reason_kind"])
                rows.append(rejected[name])
                continue
            result = summarize(timings[name], batch)
            samples = sample_gpu(runners[name], device, monitor)
            rows.append({**details[name], **result, "status": "ok", "raw_ms": timings[name],
                         "gpu_samples": samples,
                         "gpu_utilization_mean_percent": mean(row["utilization_percent"]
                                                              for row in samples) if samples else None,
                         "tflops_per_second": result["fps"] * 2 * macs / 1e12})
            logging.info("%s %d×%d, батч %d: %.2f кадр/с.", name, size, size, batch, result["fps"])
    baseline = {row["batch"]: row["batch_ms"] for row in rows
                if row["backend"] == "pytorch" and row["status"] == "ok"}
    for row in rows:
        if row["status"] == "ok":
            row["speedup_vs_pytorch"] = (baseline[row["batch"]] / row["batch_ms"]
                                         if row["batch"] in baseline else None)
    return rows, [test.paths[index] for index in positions]


def main():
    init_logging()
    parser = argparse.ArgumentParser(description="Сравнивает бэкенды локальным бенчмарком FP32.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--size", type=int, choices=SIZES)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA недоступна, замеры GPU не выполнены.")
    torch.set_num_threads(THREADS)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    sizes = (args.size,) if args.size else SIZES
    folder = RESULTS / "benchmark" / args.device
    ceiling = fp32_ceiling() if args.device == "cuda" else None
    with torch.inference_mode(), GPUObserver(args.device == "cuda") as monitor:
        for size in sizes:
            rows, paths = measure_size(size, args.device, monitor)
            if ceiling:
                for row in rows:
                    if row["status"] == "ok":
                        row["fraction_of_fp32_ceiling"] = (
                            row["tflops_per_second"] / ceiling["tflops_per_second"])
            write_json(folder / f"resnet18_{size}.json", {
                "warmups": WARMUPS, "repeats": REPEATS, "seed": SEED, "threads": THREADS,
                "timer": "perf_counter_with_device_sync" if args.device == "cuda" else "perf_counter",
                "precision": "FP32", "device": args.device, "transfer_timed": False,
                "order": "resolution_then_batch_then_rotating_backend_per_repeat",
                "trim": "floor(n*0.1)_sorted_samples_each_tail",
                "source": "real_test_images_preprocessed_before_timing", "images": paths,
                "fp32_ceiling": ceiling,
                "gpu_monitor": "nvidia-smi, устройство 0, пауза 250 мс, отдельное окно инференса"
                               if args.device == "cuda" else None,
                "rows": rows,
            })


if __name__ == "__main__":
    main()

