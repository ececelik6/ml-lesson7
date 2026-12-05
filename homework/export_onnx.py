import argparse
import logging

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import (ATOL, OPSET, RESULTS, RTOL, SIZES, THREADS, checkpoint_path, init_logging,
                    onnx_path, sha256, write_json)
from model_data import HeroDataset, load_checkpoint


def options():
    session = ort.SessionOptions()
    session.intra_op_num_threads = THREADS
    session.inter_op_num_threads = 1
    session.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return session


def cpu_session(path):
    session = ort.InferenceSession(str(path), sess_options=options(),
                                   providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("CPU-провайдеру передан неверный сеанс.")
    return session


def comparison(reference, actual):
    """Проверяет размеры, конечность и допуски для всех логитов."""
    reference, actual = np.asarray(reference), np.asarray(actual)
    if reference.shape != actual.shape or not np.isfinite(actual).all():
        raise ValueError(f"Некорректный выход: {actual.shape}, ожидалось {reference.shape}.")
    difference = np.abs(reference - actual)
    passed = bool(np.allclose(actual, reference, rtol=RTOL, atol=ATOL))
    return {"shape": list(actual.shape), "atol": ATOL, "rtol": RTOL, "passed": passed,
            "max_abs_error": float(difference.max()), "mean_abs_error": float(difference.mean()),
            "argmax_agreement": float((actual.argmax(1) == reference.argmax(1)).mean())}


def verify_graph(path, size, class_count):
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    dims = graph.graph.input[0].type.tensor_type.shape.dim
    output = graph.graph.output[0].type.tensor_type.shape.dim
    if (not dims[0].dim_param or not output[0].dim_param
            or [dim.dim_value for dim in dims[1:]] != [3, size, size]
            or output[1].dim_value != class_count
            or graph.graph.input[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT
            or not any(domain.domain in ("", "ai.onnx") and domain.version == OPSET
                       for domain in graph.opset_import)):
        raise ValueError("ONNX не соответствует требуемым виду, типу и динамическому батчу.")
    return graph


def export(size):
    model, checkpoint = load_checkpoint(size)
    data = HeroDataset("test", size)
    example = data[0][0][None]
    path = onnx_path(size)
    # Экспорт фиксирует геометрию, размер батча остаётся символическим.
    torch.onnx.export(model, example, str(path), dynamo=False, opset_version=OPSET,
                      input_names=["images"], output_names=["logits"],
                      dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}})
    verify_graph(path, size, len(checkpoint["class_to_idx"]))
    session = cpu_session(path)
    rows = []
    with torch.inference_mode():
        for batch in (1, 2, 4):
            inputs = torch.stack([data[index][0] for index in range(batch)])
            expected = model(inputs).numpy()
            actual = session.run(["logits"], {"images": inputs.numpy()})[0]
            record = {"batch": batch, **comparison(expected, actual)}
            if not record["passed"]:
                raise ValueError(f"Расхождение ONNX при размере {size}, батч {batch}: {record}.")
            rows.append(record)
    write_json(RESULTS / "onnx" / f"resnet18_{size}.json", {
        "resolution": size, "dtype": "float32", "opset": OPSET, "checker_passed": True,
        "dynamic_batch": True, "checkpoint_sha256": sha256(checkpoint_path(size)),
        "onnx_sha256": sha256(path), "device": "cpu", "providers": session.get_providers(),
        "input_source": "real_test_images", "comparisons": rows,
    })
    logging.info("ONNX %d×%d: проверка графа и батчей 1, 2, 4 прошла.", size, size)


def main():
    init_logging()
    parser = argparse.ArgumentParser(description="Экспортирует FP32 ONNX и проверяет логиты.")
    parser.add_argument("--size", type=int, choices=SIZES)
    args = parser.parse_args()
    torch.set_num_threads(THREADS)
    for size in (args.size,) if args.size else SIZES:
        export(size)


if __name__ == "__main__":
    main()

