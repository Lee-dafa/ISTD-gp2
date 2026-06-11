from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from utils.edge import mask_to_edge


class IRSTDDataset(Dataset):
    """PyTorch dataset for infrared small target detection.

    Expected directory layout:
        dataset/
          images/
          masks/
    """

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(
        self,
        root_dir,
        image_size=(512, 512),
        image_dir="images",
        mask_dir="masks",
        index_file=None,
        return_edge=False,
        edge_width=3,
    ):
        self.root_dir = Path(root_dir)
        self.image_dir = self._resolve_data_dir(image_dir)
        self.mask_dir = self._resolve_data_dir(mask_dir)
        self.index_file = self._resolve_data_path(index_file) if index_file else None
        self.image_size = tuple(image_size)
        self.return_edge = return_edge
        self.edge_width = edge_width

        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")
        if not self.mask_dir.is_dir():
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")

        mask_paths = {
            path.stem: path
            for path in self.mask_dir.iterdir()
            if path.is_file() and path.suffix.lower() in self.IMAGE_EXTENSIONS
        }
        image_paths = {
            path.stem: path
            for path in self.image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in self.IMAGE_EXTENSIONS
        }

        self.samples = []
        sample_ids = self._load_sample_ids() if self.index_file else sorted(image_paths.keys())

        for sample_id in sample_ids:
            image_path = image_paths.get(sample_id)
            if image_path is None:
                raise FileNotFoundError(
                    f"Image listed in index file was not found: {sample_id}"
                )

            mask_path = mask_paths.get(sample_id)
            if mask_path is None:
                raise FileNotFoundError(
                    f"Mask with the same filename stem was not found for image: {image_path.name}"
                )

            self.samples.append((image_path, mask_path))

        if not self.samples:
            raise RuntimeError(f"No image/mask pairs found under: {self.root_dir}")

    def _resolve_data_dir(self, data_dir):
        data_dir = Path(data_dir)
        if data_dir.is_absolute():
            return data_dir
        return self.root_dir / data_dir

    def _resolve_data_path(self, data_path):
        data_path = Path(data_path)
        if data_path.is_absolute():
            return data_path
        return self.root_dir / data_path

    def _load_sample_ids(self):
        if not self.index_file.is_file():
            raise FileNotFoundError(f"Index file not found: {self.index_file}")

        sample_ids = []
        with self.index_file.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                sample_ids.append(Path(line).stem)

        if not sample_ids:
            raise RuntimeError(f"No sample ids found in index file: {self.index_file}")

        return sample_ids

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = image.resize(self.image_size, Image.Resampling.BILINEAR)
        mask = mask.resize(self.image_size, Image.Resampling.NEAREST)

        image = np.asarray(image, dtype=np.float32) / 255.0
        mask = np.asarray(mask, dtype=np.uint8)
        mask = (mask > 0).astype(np.float32)
        edge = mask_to_edge(mask, width=self.edge_width) if self.return_edge else None

        image = torch.from_numpy(image).permute(2, 0, 1)
        mask = torch.from_numpy(mask).unsqueeze(0)

        if self.return_edge:
            edge = torch.from_numpy(edge).unsqueeze(0)
            return image, mask, edge, image_path.name

        return image, mask, image_path.name
