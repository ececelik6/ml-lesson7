import argparse
import logging
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from common import (RESULTS, ROOT, SEED, SIZES, THREADS, checkpoint_path, init_logging,
                    read_json, sha256, write_json)
from model_data import HeroDataset, INITIAL_WEIGHTS, build_model, load_checkpoint


EPOCHS = 4
BATCH = 16


def loader(split, size, device):
    return DataLoader(HeroDataset(split, size, augment=split == "train"), batch_size=BATCH,
                      shuffle=split == "train", generator=torch.Generator().manual_seed(SEED),
                      num_workers=0, pin_memory=device.type == "cuda")


def run_epoch(model, batches, size, device, optimizer=None):
    """Считает среднюю потерю и точность по изображениям, контролируя размер входа."""
    model.eval()
    if optimizer is not None:
        model.layer4[1].train()
        model.fc.train()
    count = 0
    loss_sum = torch.zeros((), device=device)
    hits = torch.zeros((), dtype=torch.int64, device=device)
    begin = perf_counter()
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in batches:
            if tuple(images.shape[1:]) != (3, size, size):
                raise ValueError(f"Неверный размер входных изображений: {tuple(images.shape)}.")
            images = images.to(device=device, memory_format=torch.channels_last, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            scores = model(images)
            loss = nn.functional.cross_entropy(scores, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            hits += (scores.detach().argmax(1) == labels).sum()
            loss_sum += loss.detach() * len(labels)
            count += len(labels)
    return {"loss": float(loss_sum / count), "accuracy": float(hits / count),
            "images": count, "seconds": perf_counter() - begin}


def train(size, device, weights_digest):
    """Дообучает последний блок ResNet-18 и классификатор на одном разрешении."""
    torch.manual_seed(SEED)
    manifest_path = RESULTS / "data_split.json"
    manifest = read_json(manifest_path)
    classes = manifest["class_to_idx"]
    split_hash = sha256(manifest_path)
    model = build_model(len(classes), pretrained=True)
    model.requires_grad_(False)
    model.layer4[1].requires_grad_(True)
    model.fc.requires_grad_(True)
    model.to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW([
        {"params": model.layer4[1].parameters(), "lr": 1e-4},
        {"params": model.fc.parameters(), "lr": 1e-3},
    ], weight_decay=1e-4)
    training, validation, test = (loader(split, size, device) for split in ("train", "val", "test"))
    best = (-1.0, float("-inf"))
    path = checkpoint_path(size)
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = []
    for epoch in range(1, EPOCHS + 1):
        train_values = run_epoch(model, training, size, device, optimizer)
        val_values = run_epoch(model, validation, size, device)
        epochs.append({"epoch": epoch, "train": train_values, "val": val_values})
        key = (val_values["accuracy"], -val_values["loss"])
        if key > best:
            best = key
            temporary = path.with_suffix(".tmp")
            torch.save({"resolution": size, "class_to_idx": classes, "selected_epoch": epoch,
                        "split_sha256": split_hash, "state_dict": model.state_dict()}, temporary)
            temporary.replace(path)
        logging.info("%d×%d, эпоха %d/%d, потеря обучения %.4f, точность валидации %.4f.",
                     size, size, epoch, EPOCHS, train_values["loss"], val_values["accuracy"])
    model, checkpoint = load_checkpoint(size, device)
    model.to(memory_format=torch.channels_last)
    test_values = run_epoch(model, test, size, device)
    with torch.inference_mode():
        sample, _ = training.dataset[0]
        shape = list(model(sample[None].to(device)).shape)
        if shape != [1, len(classes)]:
            raise ValueError("Размер выхода повторно загруженной модели неверен.")
    report = {
        "source": "real", "resolution": size, "class_to_idx": classes, "counts": manifest["counts"],
        "split_sha256": split_hash, "seed": SEED, "model": "torchvision.resnet18",
        "device": str(device), "precision": "FP32", "epochs": EPOCHS, "batch_size": BATCH,
        "initial_weights": "ResNet18_Weights.IMAGENET1K_V1", "initial_weights_sha256": weights_digest,
        "trainable": ["layer4.1", "fc"], "optimizer": "AdamW",
        "learning_rates": {"layer4.1": 1e-4, "fc": 1e-3}, "weight_decay": 1e-4,
        "resize": [size, size], "history": epochs, "selected_epoch": checkpoint["selected_epoch"],
        "test": test_values, "checkpoint_sha256": sha256(path),
        "reloaded_input_shape": [1, *sample.shape], "reloaded_output_shape": shape,
    }
    write_json(RESULTS / "training" / f"resnet18_{size}.json", report)
    logging.info("%d×%d: эпоха %d, точность независимого теста %.4f.",
                 size, size, checkpoint["selected_epoch"], test_values["accuracy"])


def main():
    init_logging()
    parser = argparse.ArgumentParser(description="Обучает четыре модели ResNet-18.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--size", type=int, choices=SIZES)
    parser.add_argument("--weights-cache", type=Path, default=ROOT / "runtime" / "torch")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA недоступна в установленном PyTorch.")
    torch.set_num_threads(THREADS)
    torch.hub.set_dir(str(args.weights_cache))
    INITIAL_WEIGHTS.get_state_dict(progress=False, check_hash=True)
    digest = sha256(args.weights_cache / "checkpoints" / INITIAL_WEIGHTS.url.rsplit("/", 1)[-1])
    if not digest.startswith("f37072fd"):
        raise ValueError("Исходные веса ImageNet не прошли проверку SHA-256.")
    for size in (args.size,) if args.size else SIZES:
        train(size, torch.device(args.device), digest)


if __name__ == "__main__":
    main()

