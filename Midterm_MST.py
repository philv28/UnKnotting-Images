"""
Midterm - At this point in time I had not yet figured out to address correctness, so my results were much simpler and only displayed the unordered skeleton
"""

import numpy as np
import matplotlib.pyplot as plt

from skimage.io import imread
from skimage.util import img_as_float
from skimage.filters import threshold_otsu, gaussian
from skimage.morphology import (skeletonize, binary_closing, remove_small_objects, square,)
from skimage.measure import label


def to_gray01(img):
    ## This method converts RGB/RGBA/gray image to float grayscale in [0,1]. ##
    g = img_as_float(img)
    if g.ndim == 3:
        if g.shape[2] == 4:
            g = g[..., :3]
        g = 0.2126 * g[..., 0] + 0.7152 * g[..., 1] + 0.0722 * g[..., 2]
    return np.clip(g, 0.0, 1.0)


def binary_from_image(img):
     ## White background + dark ink -> binary mask. ##
    gray = to_gray01(img)

    # light denoise
    gray = gaussian(gray, sigma=0.6, preserve_range=True)

    # Otsu threshold
    t = threshold_otsu(gray)

    # choose darker class as foreground
    mask_dark = gray < t
    mask_light = gray > t
    mean_dark = gray[mask_dark].mean() if mask_dark.any() else 1.0
    mean_light = gray[mask_light].mean() if mask_light.any() else 0.0
    mask = mask_dark if mean_dark < mean_light else mask_light

    # cleanup
    mask = binary_closing(mask, footprint=square(3))
    H, W = gray.shape
    min_size = max(64, (H * W) // 5000)
    mask = remove_small_objects(mask, min_size=min_size)

    # keep largest connected component
    lab = label(mask.astype(np.uint8))
    if lab.max() == 0:
        return mask

    areas = [(lab == k).sum() for k in range(1, lab.max() + 1)]
    kmax = 1 + int(np.argmax(areas))
    return (lab == kmax)


def skeleton_coords(mask):
    ## Return skeleton pixel coordinates as (N,2) array of (row, col). ##
    skel = skeletonize(mask)
    return np.column_stack(np.nonzero(skel))


def show_unordered_skeleton(gray01, coords_rc):
    ## Overlay unordered skeleton points on the original image. ##
    x = coords_rc[:, 1]  # col
    y = coords_rc[:, 0]  # row

    plt.figure()
    plt.imshow(gray01, cmap="gray")
    plt.scatter(x, y, s=8, color="deepskyblue", alpha=0.9)
    plt.title("Skeleton (unordered)")
    plt.axis("off")
    plt.savefig(r"C:\Users\phili\OneDrive\Documents\Final Project\UnKnotting-Images\Midterm_Results\Midterm_Image_6.png")
    plt.show()


def process_image(image_path):
    ## Pipeline ## 
    img = imread(image_path)
    gray01 = to_gray01(img)
    mask = binary_from_image(img)
    coords = skeleton_coords(mask)

    if coords.size == 0:
        raise RuntimeError("No skeleton pixels found.")

    show_unordered_skeleton(gray01, coords)


if __name__ == "__main__":
    image_path = r"C:\Users\phili\OneDrive\Documents\Final Project\UnKnotting-Images\Test_Images\Cursive1.jpg"
    process_image(image_path)
