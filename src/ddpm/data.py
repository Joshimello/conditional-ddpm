import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


DEFAULT_NORMALIZE = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_object_map(path="metadata/objects.json"):
    object_to_idx = load_json(path)
    return {name: int(idx) for name, idx in object_to_idx.items()}


def labels_to_multi_hot(labels, object_to_idx):
    condition = torch.zeros(len(object_to_idx), dtype=torch.float32)
    for label in labels:
        condition[object_to_idx[label]] = 1.0
    return condition


def load_condition_list(path):
    data = load_json(path)
    if not isinstance(data, list):
        raise ValueError(f"{path} should contain a list of label lists.")
    return data


def build_image_index(root):
    root = Path(root)
    image_index = {}
    for path in root.rglob("*.png"):
        image_index.setdefault(path.name, path)
    return image_index


class ICLEVRDataset(Dataset):
    def __init__(
        self,
        data_root="data",
        train_json="metadata/train.json",
        objects_json="metadata/objects.json",
        image_size=64,
    ):
        self.data_root = Path(data_root)
        self.samples = list(load_json(train_json).items())
        self.object_to_idx = load_object_map(objects_json)
        self.image_index = build_image_index(self.data_root)
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                DEFAULT_NORMALIZE,
            ]
        )

        missing = [name for name, _ in self.samples if name not in self.image_index]
        if missing:
            preview = ", ".join(missing[:5])
            raise FileNotFoundError(
                f"Could not find {len(missing)} train images under {self.data_root}. "
                f"First missing files: {preview}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, labels = self.samples[idx]
        image = Image.open(self.image_index[filename]).convert("RGB")
        condition = labels_to_multi_hot(labels, self.object_to_idx)
        return self.transform(image), condition
