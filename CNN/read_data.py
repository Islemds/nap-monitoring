import numpy as np
from PIL import Image

def image_processing(img_path):
    img = Image.open(img_path).convert("L").resize((28, 28))
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - 0.1307) / 0.3081
    return arr.reshape(1, 1, 28, 28)