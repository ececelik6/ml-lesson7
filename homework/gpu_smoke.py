import torch

from benchmark import ORTBackend, tensor_array
from common import RESULTS, onnx_path, write_json
from export_onnx import comparison
from model_data import HeroDataset, load_checkpoint


def main():
    """Запускает три бэкенда на одном реальном изображении CUDA."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = {}
    try:
        model, _ = load_checkpoint(224, "cuda")
        image = HeroDataset("test", 224)[0][0][None].to("cuda")
        with torch.inference_mode():
            output = model(image)
            torch.cuda.synchronize()
            if not output.is_cuda or not bool(torch.isfinite(output).all()):
                raise RuntimeError("Неверный выход PyTorch CUDA.")
            reference = tensor_array(output)
        rows["pytorch"] = {"ok": True, "device": str(output.device), "shape": list(output.shape)}
        print("ОК: реальный инференс PyTorch CUDA.", flush=True)
    except Exception as error:
        rows["pytorch"] = {"ok": False, "reason": str(error)}
        print(f"Ошибка PyTorch CUDA: {error}", flush=True)
    if rows["pytorch"]["ok"]:
        try:
            backend = ORTBackend(onnx_path(224), "cuda")
            value = backend.bind(image)()
            torch.cuda.synchronize()
            result = comparison(reference, tensor_array(value))
            if value.device_name().lower() != "cuda" or not result["passed"]:
                raise RuntimeError(f"Некорректный выход ORT CUDA: {result}")
            rows["onnxruntime"] = {"ok": True, "providers": backend.providers, **result}
            print("ОК: реальный инференс ONNX Runtime CUDA.", flush=True)
        except Exception as error:
            rows["onnxruntime"] = {"ok": False, "reason": str(error)}
            print(f"Ошибка ONNX Runtime CUDA: {error}", flush=True)
        try:
            import torch_tensorrt
            with torch.inference_mode():
                compiled = torch_tensorrt.compile(
                    model, ir="dynamo", inputs=[image], enabled_precisions={torch.float32},
                    require_full_compilation=True, disable_tf32=True)
                value = compiled(image)
                torch.cuda.synchronize()
                result = comparison(reference, tensor_array(value))
                if not value.is_cuda or not result["passed"]:
                    raise RuntimeError(f"Некорректный выход TensorRT CUDA: {result}")
            rows["torch_tensorrt"] = {"ok": True, **result}
            print("ОК: реальный инференс Torch-TensorRT CUDA.", flush=True)
        except Exception as error:
            rows["torch_tensorrt"] = {"ok": False, "reason": str(error)}
            print(f"Ошибка Torch-TensorRT CUDA: {error}", flush=True)
    write_json(RESULTS / "gpu_smoke.json", rows)
    return int(len(rows) != 3 or not all(row["ok"] for row in rows.values()))


if __name__ == "__main__":
    raise SystemExit(main())
