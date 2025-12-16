## Midterm_MST.py

This program implements a visualization pipeline for handwritten or self-crossing shapes in images. Given an input image with a light background and dark ink, the script segments the foreground, skeletonizes it into a one-pixel-wide curve, and displays the resulting skeleton as an unordered set of points overlaid on the original image.

This is where I got to at the point of the midterm presentation being due. I did not yet understand how to properly order the skeleton, or how to show that it was in the correct order, but I did understand how to extract a skeleton from an image.

### Usage

1. Open `Midterm_MST.py` and set the `image_path` variable at the bottom of the file to point to your input image.
2. Run the script from the command line:
   ```bash
   python unordered_skeleton.py
