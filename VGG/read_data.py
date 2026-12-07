from PIL import Image
import numpy as np
import torchvision.transforms as transforms

def image_processing(img_path):
    img = Image.open(img_path).convert("RGB")
    
    transform = transforms.Compose([
        transforms.Resize(32),
        transforms.CenterCrop(32),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                           (0.2023, 0.1994, 0.2010))
    ])
    
    img_tensor = transform(img)
    img_arr = img_tensor.numpy()[np.newaxis, :] 
    
    return img_arr

