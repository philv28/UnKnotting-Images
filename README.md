## Midterm_MST.py

This program implements a visualization pipeline for handwritten or self-crossing shapes in images. Given an input image with a light background and dark ink, the script segments the foreground, skeletonizes it into a one-pixel-wide curve, and displays the resulting skeleton as an unordered set of points overlaid on the original image.

This is where I got to at the point of the midterm presentation being due. I did not yet understand how to properly order the skeleton, or how to show that it was in the correct order, but I did understand how to extract a skeleton from an image.

### Usage

1. Open `Midterm_MST.py` and set the `image_path` variable at the bottom of the file to point to your input image. Then just run the code.


## MST Unknotting Pipeline (with Ambiguity Flags)

This script (`Final_MST.py`) takes a single input image containing a thin object or stroke (for example, cursive handwriting or a parasite), extracts a skeleton, and produces an ordered traversal of that skeleton using a **tangent-aware kNN graph and a Minimum Spanning Tree (MST)**. The final ordering backbone is obtained by computing the **weighted diameter path** of the MST via two Dijkstra sweeps.

In addition to producing an ordering, the pipeline includes an **ambiguity detector** that flags parts of the path that are likely unreliable due to:
- proximity to **junctions** in the skeleton (high-degree pixels),
- strong **branch length asymmetry** at junctions,
- large **geodesic jumps** along the skeleton (measured with BFS),
- sharp **tangent direction changes** between consecutive points.

When visualization is enabled, the script displays:
1. The **unordered subsampled skeleton points**.
2. The **diameter ordering**, colored by normalized index, with ambiguous points marked by red `x` symbols.

### Installation

Install the required dependencies with:

```bash
pip install numpy scipy scikit-image networkx matplotlib pillow
```
### Usage

1. Open `Final_MST.py` and set the `image_path` variable on line 331 to point to your input image. Then just run the code.

## CST Unknotting Pipeline (Clustered Spanning Tree)

This script (`Final_CST.py`) implements a **Clustered Spanning Tree (CST)**–based ordering method inspired by *Eshleman & Singh (2017)*. Starting from a single image containing a thin, self-crossing object (e.g., parasites or cursive strokes), the pipeline extracts a skeleton and produces a **global ordering of skeleton points** by combining **hierarchical clustering**, **geometric features**, and **skeleton-aware distances** :contentReference[oaicite:0]{index=0}.

Unlike the MST approach, which builds a kNN graph directly, the CST method incrementally merges clusters of points and explicitly selects the **best bridge** between clusters at each merge step. This helps reduce long-range shortcuts that ignore the underlying skeleton topology.

---

### CST

1. **Clustered Spanning Tree (CST)**  
   - Points are hierarchically clustered using agglomerative clustering.
   - At each merge, a small set of candidate endpoints from each cluster is evaluated.
   - The best connecting edge is chosen using a cost that blends:
     - Euclidean distance,
     - tangent misalignment,
     - normalized skeleton geodesic distance.

2. **Ordering**  
   The final ordering is extracted as the **weighted diameter path** of the CST.

When visualization is enabled, the ordered path is shown overlaid on the original image and colored by traversal index.

---

### Installation

Install the required dependencies with:

```bash
pip install numpy scipy scikit-image networkx matplotlib pillow
```

### Usage

1. Open `Final_CST.py` and set the `image_path` variable on line 239 to point to your input image. Then just run the code.