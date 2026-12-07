import csv
import shutil
from pathlib import Path
import numpy as np
from torchvision import datasets


def prepare_cifar10_jpg_and_csv(
    data_dir: str = "./data",
    val_per_class: int = 1000,
    seed: int = 42,
    clean_raw: bool = True,
    quality: int = 95,
):
    """
    Structure :
      data_cifar10/
        ├── train/0..9/*.jpg  (40 000 images)
        ├── val/0..9/*.jpg    (10 000 images)
        ├── test/0..9/*.jpg   (10 000 images)
        ├── train.csv
        ├── val.csv
        └── test.csv
    """
    out_path = Path(data_dir)
    full_train = datasets.CIFAR10(root=out_path, train=True, download=True)
    test_set = datasets.CIFAR10(root=out_path, train=False, download=True)

    rng = np.random.default_rng(seed)
    targets = np.array(full_train.targets)

    val_idx = np.concatenate([
        rng.choice(np.where(targets == c)[0], val_per_class, replace=False)
        for c in range(10)
    ])
    train_idx = np.setdiff1d(np.arange(len(targets)), val_idx)

    splits = {
        "train": (full_train, train_idx),
        "val": (full_train, val_idx),
        "test": (test_set, np.arange(len(test_set))),
    }

    for split_name, (dataset, indices) in splits.items():
        for c in range(10):
            (out_path / split_name / str(c)).mkdir(parents=True, exist_ok=True)

        csv_file = out_path / f"{split_name}.csv"
        counts = np.zeros(10, dtype=int)

        with open(csv_file, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filepath", "label", "class_name"])

            for idx in indices:
                img, label = dataset[idx]
                label = int(label)
                class_name = dataset.classes[label]
                rel_path = Path(split_name) / str(label) / f"{idx:05d}.jpg"
                img.save(out_path / rel_path, format="JPEG", quality=quality)
                writer.writerow([rel_path.as_posix(), label, class_name])
                counts[label] += 1

        print(f"[{split_name.upper()}] Total : {len(indices)} | Par classe : {counts.tolist()}")

    if clean_raw:
        raw_folder = out_path / "cifar-10-batches-py"
        if raw_folder.exists():
            shutil.rmtree(raw_folder)
        raw_archive = out_path / "cifar-10-python.tar.gz"
        if raw_archive.exists():
            raw_archive.unlink()


if __name__ == "__main__":
    prepare_cifar10_jpg_and_csv()