import albumentations as A
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import cv2

image = cv2.imread("images/cat/download.jpg")

bboxes = [[13, 170, 223, 410]]  # ONLY 4 values

def plot_samples(images, bboxes):
    cols = 5
    rows = (len(images) + cols - 1) // cols
    plt.figure(figsize=(18, 8))

    for i, img in enumerate(images):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(img)
        plt.axis("off")

    plt.tight_layout()
    plt.show()

def draw_bbox(img, bbox, color=(255, 0, 0), thickness=3):
    x1, y1, x2, y2 = map(int, bbox)
    img = img.copy()
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    return img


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
], bbox_params=A.BboxParams(
        format="pascal_voc",
        label_fields=[],
        min_area=2048,
        min_visibility=0.3,
        clip = True
    )
)

image_list = []
bbox_list = []

for i in range(5):
    augmented = transform(image=image, bboxes=bboxes)
    transformed_img = augmented["image"]
    transformed_bbox = augmented["bboxes"][0][:4]   # remove label

    if len(augmented["bboxes"]) == 0:
        continue

    # draw bbox on the image
    boxed_img = draw_bbox(transformed_img, transformed_bbox)

    image_list.append(boxed_img)
    bbox_list.append(transformed_bbox)

plot_samples(image_list, bbox_list)
