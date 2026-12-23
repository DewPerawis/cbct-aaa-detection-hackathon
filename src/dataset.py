"""Dataset for grayscale CBCT slices stored in a local folder you are allowed to use."""

from pathlib import Path

import numpy as np
from PIL import Image
from torch import from_numpy
from torch.utils.data import Dataset

from splits import split_train_val_indices  # noqa: F401  (kept in its own file so it works without PyTorch)


class CBCTDataset(Dataset):
    """Load slices on demand as float tensors of shape (1, image_size, image_size).

    dataset_info: DataFrame with an `img_name` column, plus one 0/1 column per class.
    class_labels: dict that maps a class name to its output index.

    Pixel values stay in the 0-255 range, as in the original training run.
    """

    def __init__(self, img_dir, dataset_info, class_labels, image_size=224, has_labels=True):
        self.img_dir = Path(img_dir)
        self.names = dataset_info["img_name"].tolist()
        self.image_size = image_size
        self.labels = None
        if has_labels:
            ordered = sorted(class_labels, key=class_labels.get)
            self.labels = (dataset_info[ordered].to_numpy() == 1).astype(np.float32)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        with Image.open(self.img_dir / self.names[index]) as image:
            image = image.convert("L").resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
            x = from_numpy(np.array(image, dtype=np.float32)).unsqueeze(0)
        if self.labels is None:
            return x
        return x, from_numpy(self.labels[index])
