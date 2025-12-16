# CST Method Implementation Based on Ryan Eshleman and Rahul Singh. 2017

from __future__ import annotations

from collections import deque

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from PIL import Image
from scipy.spatial import cKDTree
from scipy.cluster.hierarchy import linkage
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize, remove_small_objects, binary_closing, disk
from skimage.measure import label, regionprops


# Preprocessing helpers
def keep_largest_connected_component(mask: np.ndarray) -> np.ndarray:
    # Keep only the largest connected component in a binary mask.
    lab = label(mask)
    if lab.max() == 0:
        return mask

    biggest = max(regionprops(lab), key=lambda r: r.area).label
    return lab == biggest


def subsample(coords_rc: np.ndarray, max_points: int, rng: np.random.Generator) -> np.ndarray:
    # Randomly subsample coordinates (row, col) to at most max_points.
    if len(coords_rc) <= max_points:
        return coords_rc
    idx = rng.choice(len(coords_rc), size=max_points, replace=False)
    return coords_rc[idx]


# Skeleton graph utilities (geodesic distances on the skeleton)
def skeleton_pixel_graph(skel: np.ndarray):
    # Build an 8-neighbor graph over every skeleton pixel.
    ys, xs = np.where(skel)
    coords_xy = np.column_stack([xs, ys]).astype(int)

    pix2id = {(int(x), int(y)): i for i, (x, y) in enumerate(coords_xy)}
    offsets = [(-1, -1), (-1, 0), (-1, 1),
               (0, -1),           (0, 1),
               (1, -1),  (1, 0),  (1, 1)]

    nbrs = [[] for _ in range(len(coords_xy))]
    for (x, y), i in pix2id.items():
        for dx, dy in offsets:
            j = pix2id.get((x + dx, y + dy))
            if j is not None:
                nbrs[i].append(j)

    kdt = cKDTree(coords_xy.astype(float))
    return coords_xy, nbrs, kdt


def bfs_geodesic_distance(nbrs, s: int, t: int, cap: int = 300) -> int:
    # Unweighted shortest path distance between skeleton pixels s and t (BFS),
    # capped so it doesn't blow up runtime.
    if s == t:
        return 0

    q = deque([s])
    dist = {s: 0}

    while q:
        u = q.popleft()
        du = dist[u]
        if du >= cap:
            continue

        for v in nbrs[u]:
            if v in dist:
                continue
            if v == t:
                return du + 1
            dist[v] = du + 1
            q.append(v)

    return cap + 1


# Local feature: tangent estimation (PCA in a local neighborhood)
def estimate_tangents(points_xy: np.ndarray, kdt: cKDTree, radius: float) -> np.ndarray:
    # Estimate a unit tangent direction at each point by PCA on neighbors
    # within a given radius.
    
    tangents = np.zeros_like(points_xy, dtype=float)

    for i, p in enumerate(points_xy):
        idx = kdt.query_ball_point(p, r=radius)
        if len(idx) < 3:
            tangents[i] = np.array([1.0, 0.0])
            continue

        P = points_xy[idx] - p
        C = P.T @ P
        w, v = np.linalg.eigh(C)
        t = v[:, np.argmax(w)]
        tangents[i] = t / (np.linalg.norm(t) + 1e-12)

    return tangents


# Edge scoring (Euclidean + tangent mismatch + skeleton geodesic penalty)
def edge_weight(i: int, j: int, points_xy: np.ndarray, tangents: np.ndarray, snap_idx: np.ndarray, nbrs,
                lam: float = 6.0, mu: float = 2.0, geo_cap: int = 40) -> float:
    # Score an edge between points i and j.
    eu = float(np.linalg.norm(points_xy[i] - points_xy[j]))
    ang = 1.0 - float(abs(np.dot(tangents[i], tangents[j])))

    gi = int(snap_idx[i])
    gj = int(snap_idx[j])
    geo = min(bfs_geodesic_distance(nbrs, gi, gj, cap=geo_cap), geo_cap)

    return eu + lam * ang + mu * (geo / geo_cap)


# CST construction (hierarchical clustering + "best bridge" between clusters)
def build_cst(points_xy: np.ndarray, tangents: np.ndarray, skel: np.ndarray, lam: float = 6.0, mu: float = 2.0,
              K: int = 20, linkage_method: str = "average", linkage_metric: str = "euclidean") -> nx.Graph:
    # Build a CST over the sampled points:
    # Initialize clustering
    _, nbrs, pix_kdt = skeleton_pixel_graph(skel)
    _, snap_idx = pix_kdt.query(points_xy)
    Z = linkage(points_xy, method=linkage_method, metric=linkage_metric)

    n = len(points_xy)
    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    next_id = n

    T = nx.Graph()
    T.add_nodes_from(range(n))

    for a, b, *_ in Z:
        A = clusters[int(a)]
        B = clusters[int(b)]

        ptsA = points_xy[A]
        ptsB = points_xy[B]
        cA = ptsA.mean(axis=0)
        cB = ptsB.mean(axis=0)

        # Candidate endpoints: pick up to K points nearest the other cluster's centroid
        candA = [A[ii] for ii in np.argsort(np.linalg.norm(ptsA - cB, axis=1))[:K]]
        candB = [B[jj] for jj in np.argsort(np.linalg.norm(ptsB - cA, axis=1))[:K]]

        best_i, best_j = candA[0], candB[0]
        best_w = float("inf")

        for i in candA:
            for j in candB:
                w = edge_weight(i, j, points_xy, tangents, snap_idx, nbrs, lam=lam, mu=mu)
                if w < best_w:
                    best_w = w
                    best_i, best_j = i, j

        T.add_edge(best_i, best_j, weight=best_w)

        clusters[next_id] = A + B
        next_id += 1

    return T


# Ordering from the tree: take the weighted diameter path
def tree_diameter_path(T: nx.Graph) -> list[int]:
    # Return the node indices along the weighted diameter path of a tree-like graph.
    start = next(iter(T.nodes))
    d1 = nx.single_source_dijkstra_path_length(T, start, weight="weight")
    u = max(d1, key=d1.get)

    d2, paths = nx.single_source_dijkstra(T, u, weight="weight")
    v = max(d2, key=d2.get)

    return paths[v]



# Main pipeline


def cst_unknot_order(image_path: str, max_points: int = 2500, tangent_radius: float = 10.0, lam: float = 6.0, 
                     mu: float = 2.0, seed: int = 0, show: bool = True) -> np.ndarray:
    # End-to-end CST ordering:
    rng = np.random.default_rng(seed)

    # Load image
    img = np.asarray(Image.open(image_path).convert("L"))

    # Threshold and clean up mask
    t = threshold_otsu(img)
    mask = img < t
    mask = binary_closing(mask, disk(2))
    mask = remove_small_objects(mask, min_size=200)
    mask = keep_largest_connected_component(mask)

    # Skeletonize
    skel = skeletonize(mask)

    # Extract skeleton pixels and sample them
    coords_rc = np.column_stack(np.where(skel))
    if len(coords_rc) < 50:
        raise RuntimeError("Skeleton too small; try adjusting preprocessing parameters.")

    coords_rc = subsample(coords_rc, max_points=max_points, rng=rng)
    points_xy = coords_rc[:, ::-1].astype(float)  # (r,c) -> (x,y)

    # Local tangents
    kdt = cKDTree(points_xy)
    tangents = estimate_tangents(points_xy, kdt=kdt, radius=tangent_radius)

    # CST + ordering
    T = build_cst(points_xy, tangents, skel, lam=lam, mu=mu)
    order_idx = tree_diameter_path(T)
    ordered_xy = points_xy[order_idx]

    if show:
        fig, ax = plt.subplots()
        ax.imshow(img, cmap="gray")

        c = np.linspace(0, 1, len(ordered_xy))
        sc = ax.scatter(ordered_xy[:, 0], ordered_xy[:, 1], c=c, cmap="viridis", s=18)

        plt.colorbar(sc, ax=ax, label="Order index")
        ax.set_title("Improved CST ordering")
        ax.axis("off")
        plt.savefig(r"C:\Users\phili\OneDrive\Documents\Final Project\UnKnotting-Images\Final_CST_Results\CST_Image_6.png")
        plt.show()

    return ordered_xy


if __name__ == "__main__":
    cst_unknot_order(
        image_path=r"C:\Users\phili\OneDrive\Documents\Final Project\UnKnotting-Images\Test_Images\Parasite2.png",
        show=True
    )
