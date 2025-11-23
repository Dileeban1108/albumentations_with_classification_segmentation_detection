import albumentations as A
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

image = Image.open("images/sample.png")
mask = Image.open("images/masked.png")

def plot_samples(image_list):
    cols = 5
    rows = (len(image_list) + cols - 1) // cols
    plt.figure(figsize=(15, 6))

    for i, img in enumerate(image_list):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(img)
        plt.axis("off")

    plt.tight_layout()
    plt.show()

transform = A.Compose([
    A.Resize(width=1920, height=1080),
    A.RandomCrop(width=1280, height=720),
    A.Rotate(limit=40, p=0.9),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.1),
    A.RGBShift(r_shift_limit=25, g_shift_limit=25, b_shift_limit=25, p=0.9),
    A.OneOf([
        A.Blur(blur_limit=3, p=0.1),
        A.ColorJitter(p=0.5)
    ], p=0.1),
])

mask = mask.resize(image.size, Image.NEAREST)

image_list = []
image = np.array(image)
mask = np.array(mask)

for i in range(5):
    augmentation = transform(image=image, mask=mask)
    transformed_img = augmentation["image"]
    transformed_mask = augmentation["mask"]
    image_list.append(transformed_img)
    image_list.append(transformed_mask)

plot_samples(image_list)
