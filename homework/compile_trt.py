import argparse
import logging

import torch

from benchmark import load_trt_engine, skipped_row
from common import RESULTS, ROOT, SIZES, WEIGHTS, checkpoint_path, init_logging, sha256, write_json
from export_onnx import comparison
from model_data import HeroDataset, load_checkpoint


def compile_one(size, maximum):
    """Проверяет инференс из сохранённого движка на границах профиля."""
    import torch_tensorrt

    model, checkpoint = load_checkpoint(size, "cuda")
    data = HeroDataset("test", size)
    minimum, optimum = 1, min(8, maximum)
    all_inputs = torch.stack([data[index][0] for index in range(maximum)]).to("cuda")
    example = all_inputs[:optimum]
    dimension = torch.export.Dim("batch", min=minimum, max=maximum)
    # Динамический размер закрепляется в экспортированной программе до компиляции.
    program = torch.export.export(model, (example,), dynamic_shapes=({0: dimension},))
    profile = torch_tensorrt.Input(min_shape=(minimum, 3, size, size),
                                  opt_shape=(optimum, 3, size, size),
                                  max_shape=(maximum, 3, size, size), dtype=torch.float32)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    ROOT.joinpath("runtime").mkdir(exist_ok=True)
    destination = WEIGHTS / f"resnet18_{size}_trt.pth"
    temporary = WEIGHTS / f"resnet18_{size}_trt.tmp"
    # compile_and_save использует удаляемые отображения файлов и недоступен на Windows.
    compiled = torch_tensorrt.dynamo.compile(
        program, arg_inputs=[profile],
        enabled_precisions={torch.float32}, require_full_compilation=True, disable_tf32=True,
        workspace_size=512 * 2**20, timing_cache_path=str(ROOT / "runtime" / "trt_cache.bin"),
    )
    # Полностью скомпилированный модуль сохраняет план и имена привязок.
    torch.save({
        "plan": bytes(compiled.serialized_engine),
        "inputs": compiled.input_binding_names,
        "outputs": compiled.output_binding_names,
    }, temporary)
    del compiled
    torch.cuda.empty_cache()
    reloaded = load_trt_engine(temporary)
    checks = []
    with torch.inference_mode():
        for batch in sorted({minimum, optimum, maximum}):
            inputs = all_inputs[:batch]
            reference = model(inputs).cpu().numpy()
            actual = reloaded(inputs).cpu().numpy()
            torch.cuda.synchronize()
            measured = comparison(reference, actual)
            if not measured["passed"]:
                raise RuntimeError(f"Движок не прошёл проверку батча {batch}: {measured}")
            checks.append({"batch": batch, **measured})
    temporary.replace(destination)
    return {
        "resolution": size, "precision": "FP32", "device": "cuda",
        "gpu": torch.cuda.get_device_name(0), "torch_tensorrt_version": torch_tensorrt.__version__,
        "profile": {"min": minimum, "opt": optimum, "max": maximum},
        "checkpoint_sha256": sha256(checkpoint_path(size)),
        "engine_sha256": sha256(destination), "classes": len(checkpoint["class_to_idx"]),
        "inference_verified": True, "comparisons": checks,
    }


def main():
    init_logging()
    parser = argparse.ArgumentParser(description="Собирает и проверяет динамические TensorRT-движки.")
    parser.add_argument("--size", type=int, choices=SIZES)
    parser.add_argument("--max-batch", type=int, choices=(4, 8, 16, 32, 64),
                        help="Заменяет консервативный максимум профиля")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA недоступна: ни один TensorRT-движок не был собран.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    errors = 0
    for size in (args.size,) if args.size else SIZES:
        destination = RESULTS / "trt" / f"resnet18_{size}.json"
        attempts = []
        for maximum in (args.max_batch,) if args.max_batch else (64, 32, 16, 8, 4):
            try:
                row = compile_one(size, maximum)
            except Exception as error:
                failure = skipped_row({"max_batch": maximum}, error)
                attempts.append(failure)
                logging.error("TensorRT %d×%d, максимум батча %d: %s", size, size, maximum, error)
                if args.max_batch or maximum == 4 or failure["reason_kind"] != "out_of_memory":
                    write_json(destination, {"resolution": size, "device": "cuda", "precision": "FP32",
                                             "inference_verified": False, "attempts": attempts,
                                             "reason": failure["reason"]})
                    errors += 1
                    break
            else:
                write_json(destination, {**row, "attempts": attempts})
                logging.info("TensorRT %d×%d: сохранён и проверен на GPU, максимум батча %d.",
                             size, size, maximum)
                break
            finally:
                torch.cuda.empty_cache()
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())

