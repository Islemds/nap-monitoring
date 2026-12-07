import os
import pickle
import tarfile
import urllib.request

import numpy as np
from PIL import Image
from tqdm import tqdm

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
RAW_DIR = os.path.join(ROOT, "raw_cifar")

SPLITS = {
    "train": [f"data_batch_{i}" for i in range(1, 6)],
    "test": ["test_batch"],
}


def download_and_extract():
    os.makedirs(RAW_DIR, exist_ok=True)
    archive = os.path.join(RAW_DIR, "cifar-10-python.tar.gz")
    extracted = os.path.join(RAW_DIR, "cifar-10-batches-py")

    if not os.path.exists(archive):
        print("Downloading CIFAR-10...")
        urllib.request.urlretrieve(URL, archive)

    if not os.path.exists(extracted):
        print("Extracting...")
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(RAW_DIR)

    return extracted


def load_batch(path):
    with open(path, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return images, np.array(batch[b"labels"])


def save_as_jpg(images, labels, split):
    out_dir = os.path.join(DATA_DIR, split)
    for label in range(10):
        os.makedirs(os.path.join(out_dir, str(label)), exist_ok=True)

    for i, (img, label) in enumerate(tqdm(zip(images, labels), total=len(labels), desc=split)):
        Image.fromarray(img).save(os.path.join(out_dir, str(label), f"{i:05d}.jpg"))


def main():
    batches_dir = download_and_extract()

    for split, batch_names in SPLITS.items():
        loaded = [load_batch(os.path.join(batches_dir, name)) for name in batch_names]
        images = np.concatenate([imgs for imgs, _ in loaded])
        labels = np.concatenate([lbls for _, lbls in loaded])
        save_as_jpg(images, labels, split)

    print(f"Done, images saved in {DATA_DIR}")


if __name__ == "__main__":
    main()