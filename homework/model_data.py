from pathlib import PurePosixPath

import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from common import DATA, RESULTS, checkpoint_path, read_json


NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
INITIAL_WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


class HeroDataset(Dataset):
    """Читает только пути выбранного раздела и меняет размер ровно один раз."""

    def __init__(self, split, size, augment=False):
        manifest = read_json(RESULTS / "data_split.json")
        self.paths = manifest["splits"][split]
        self.classes = manifest["class_to_idx"]
        steps = [transforms.Resize((size, size), antialias=True)]
        if augment:
            steps.append(transforms.RandomHorizontalFlip(0.5))
        self.transform = transforms.Compose([*steps, transforms.ToTensor(), NORMALIZE])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(DATA / path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.classes[PurePosixPath(path).parts[1]]


def build_model(classes, pretrained=False):
    """Использует ту же архитектуру torchvision, что и пример урока."""
    model = resnet18(weights=INITIAL_WEIGHTS if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, classes)
    return model


def load_checkpoint(size, device="cpu"):
    """Восстанавливает все веса модели с информацией о размере и классах."""
    saved = torch.load(checkpoint_path(size), map_location="cpu", weights_only=True)
    if saved["resolution"] != size:
        raise ValueError(f"Контрольная точка содержит неверное разрешение: {size}.")
    model = build_model(len(saved["class_to_idx"]))
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval(), saved

