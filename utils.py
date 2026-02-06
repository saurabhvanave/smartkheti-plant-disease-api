import numpy as np
from PIL import Image

IMG_SIZE = 224

def preprocess_image(image_file):
    img = Image.open(image_file).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))

    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    return img_array
