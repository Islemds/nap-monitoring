import gzip
import os
import struct
import urllib.request

import numpy as np
from PIL import Image
from tqdm import tqdm

MIRRORS = [
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
]

IMAGES_FILE = "t10k-images-idx3-ubyte.gz"
LABELS_FILE = "t10k-labels-idx1-ubyte.gz"

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
RAW_DIR = os.path.join(ROOT, "raw_fashion_mnist")


def download(filename):
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, filename)
    if os.path.exists(path):
        return path

    for mirror in MIRRORS:
        try:
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(mirror + filename, path)
            return path
        except Exception as e:
            print(f"  failed on {mirror} ({e})")

    raise RuntimeError(f"Could not download {filename}")


def load_images(path):
    with gzip.open(path, "rb") as f:
        _, n, rows, cols = struct.unpack(">IIII", f.read(16))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows, cols)


def load_labels(path):
    with gzip.open(path, "rb") as f:
        f.read(8)  # skip header
        return np.frombuffer(f.read(), dtype=np.uint8)


def save_as_jpg(images, labels, split):
    out_dir = os.path.join(DATA_DIR, split)
    for label in range(10):
        os.makedirs(os.path.join(out_dir, str(label)), exist_ok=True)

    for i, (img, label) in enumerate(tqdm(zip(images, labels), total=len(labels), desc=split)):
        Image.fromarray(img).save(os.path.join(out_dir, str(label), f"{i:05d}.jpg"))


def main():
    images = load_images(download(IMAGES_FILE))
    labels = load_labels(download(LABELS_FILE))
    save_as_jpg(images, labels, "test")

    print(f"Done, images saved in {DATA_DIR}")


if __name__ == "__main__":
    main()