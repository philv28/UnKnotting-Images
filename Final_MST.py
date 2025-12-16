# mst_unknot_pipeline_ambiguity_min.py
# Dependencies: numpy, scipy, scikit-image, networkx, matplotlib, pillow
# pip install numpy scipy scikit-image networkx matplotlib pillow

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from PIL import Image
from scipy.spatial import cKDTree
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize, remove_small_objects, binary_closing, disk
from skimage.measure import label, regionprops
from collections import deque

# Helpers
def _largest_cc(mask: np.ndarray) -> np.ndarray:
    lab = label(mask)
    if lab.max() == 0:
        return mask
    biggest = max(regionprops(lab), key=lambda r: r.area).label
    return lab == biggest


def _subsample(coords_rc: np.ndarray, max_points: int, rng: np.random.Generator) -> np.ndarray:
    n = coords_rc.shape[0]
    if n <= max_points:
        return coords_rc
    return coords_rc[rng.choice(n, size=max_points, replace=False)]


# Local feature: tangents (PCA in a neighborhood)
def _estimate_tangents(points_xy: np.ndarray, radius: float) -> np.ndarray:
    kdt = cKDTree(points_xy)
    N = len(points_xy)
    tangents = np.zeros((N, 2), float)

    for i, p in enumerate(points_xy):
        idx = kdt.query_ball_point(p, r=radius)
        if len(idx) < 3:
            tangents[i] = (1.0, 0.0)
            continue
        P = points_xy[idx] - p
        C = P.T @ P
        w, v = np.linalg.eigh(C)
        t = v[:, np.argmax(w)]
        tangents[i] = t / (np.linalg.norm(t) + 1e-12)

    return tangents


def _build_knn_graph(points_xy: np.ndarray, tangents: np.ndarray, k: int, lam: float) -> nx.Graph:
    # Build a weighted kNN graph where edge cost blends Euclidean distance with tangent misalignment.
    kdt = cKDTree(points_xy)
    _, nbrs = kdt.query(points_xy, k=min(k + 1, len(points_xy)))

    G = nx.Graph()
    G.add_nodes_from(range(len(points_xy)))

    for i in range(len(points_xy)):
        for j in nbrs[i][1:]:
            if j == i:
                continue
            eu = float(np.linalg.norm(points_xy[i] - points_xy[j]))
            ang = 1.0 - float(abs(np.dot(tangents[i], tangents[j])))  # 0 aligned/anti, 1 orthogonal
            w = eu + lam * ang
            if G.has_edge(i, j):
                if w < G[i][j]["weight"]:
                    G[i][j]["weight"] = w
            else:
                G.add_edge(i, j, weight=w)

    return G


def _tree_diameter_path(T: nx.Graph) -> list[int]:
    # Return the node path for the weighted diameter of tree T via two Dijkstra sweeps.
    start = next(iter(T.nodes))
    dist1 = nx.single_source_dijkstra_path_length(T, start, weight="weight")
    u = max(dist1, key=dist1.get)

    dist2 = nx.single_source_dijkstra_path_length(T, u, weight="weight")
    v = max(dist2, key=dist2.get)

    _, paths = nx.single_source_dijkstra(T, u, weight="weight")
    return paths[v]


# Ambiguity detection
def skeleton_pixel_graph(skel: np.ndarray):
    # Build an 8-connected pixel graph from a skeleton mask, returning coordinates, neighbor lists, and a KDTree for queries.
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

    return coords_xy, nbrs, cKDTree(coords_xy.astype(float))


def junction_indices(nbrs, min_degree: int) -> np.ndarray:
    # Return indices of nodes whose degree meets or exceeds the given threshold.
    deg = np.fromiter((len(ns) for ns in nbrs), dtype=int)
    return np.where(deg >= min_degree)[0]


def bfs_geodesic(nbrs, s: int, t: int, cap: int) -> int:
    # Bounded BFS that returns the hop distance between two nodes, or cap+1 if beyond cap.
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


def branch_lengths_at_junction(nbrs, j: int, deg_cap: int, walk_cap: int):
    lengths = []
    for nb in nbrs[j]:
        prev, cur, steps = j, nb, 1
        while steps < walk_cap:
            d = len(nbrs[cur])
            if d == 1 or (d >= deg_cap and cur != j):
                break
            nxts = [x for x in nbrs[cur] if x != prev]
            if len(nxts) != 1:
                break
            prev, cur = cur, nxts[0]
            steps += 1
        lengths.append(steps)
    return lengths


def detect_ambiguity(skel: np.ndarray, ordered_xy: np.ndarray, ordered_tangents: np.ndarray | None, junction_min_degree: int = 4,
                    junction_radius_px: float = 4.0, tau_geo: int = 6, tau_theta_rad: float = 0.9, branch_asym_ratio: float = 2.0,
                    bfs_cap: int = 300,
):
    # Flag points along an ordered path that are likely ambiguous by proximity to skeleton junctions, 
    # branch length asymmetry, large geodesic jumps, or sharp tangent changes; returns masks and diagnostics.
    ordered_xy = np.asarray(ordered_xy, float)
    coords_xy, nbrs, kdt = skeleton_pixel_graph(skel)

    junc_idx = junction_indices(nbrs, min_degree=junction_min_degree)
    junc_xy = coords_xy[junc_idx] if len(junc_idx) else np.zeros((0, 2), int)

    _, snap_idx = kdt.query(ordered_xy, k=1)
    snap_idx = snap_idx.astype(int)

    M = len(ordered_xy)
    ambiguous = np.zeros(M, dtype=bool)

    # Near junction + branch asymmetry
    if len(junc_xy):
        j_kdt = cKDTree(junc_xy.astype(float))
        d_to_j, nn_j = j_kdt.query(ordered_xy, k=1)
        near = d_to_j <= junction_radius_px
        ambiguous |= near

        for i in np.where(near)[0]:
            jpix = int(junc_idx[int(nn_j[i])])
            lens = branch_lengths_at_junction(nbrs, jpix, deg_cap=junction_min_degree, walk_cap=bfs_cap)
            if len(lens) >= 3:
                mx, mn = max(lens), max(1, min(lens))
                if (mx / mn) >= branch_asym_ratio:
                    ambiguous[i] = True

    # Geodesic jumps (BFS on skeleton pixel graph)
    geo_steps = np.zeros(max(0, M - 1), dtype=float)
    for i in range(M - 1):
        geo_steps[i] = bfs_geodesic(nbrs, int(snap_idx[i]), int(snap_idx[i + 1]), cap=bfs_cap)
        if geo_steps[i] > tau_geo:
            ambiguous[i] = True
            ambiguous[i + 1] = True

    # Tangent jumps
    dtheta = None
    if ordered_tangents is not None and len(ordered_tangents) == M:
        t = np.asarray(ordered_tangents, float)
        dots = np.clip(np.abs(np.sum(t[:-1] * t[1:], axis=1)), 0.0, 1.0)
        dtheta = np.arccos(dots)
        bad = dtheta > tau_theta_rad
        for i in np.where(bad)[0]:
            ambiguous[i] = True
            ambiguous[i + 1] = True

    return {"ambiguous_mask": ambiguous, "junction_xy": junc_xy, "geo_steps": geo_steps, "dtheta": dtheta}



# Main pipeline
def mst_unknot_order(
    image_path: str,
    max_points: int = 2500,
    tangent_radius: float = 10.0,
    knn_k: int = 14,
    lam: float = 6.0,
    seed: int = 0,
    show: bool = True,
) -> dict:
    # End-to-end pipeline: load image, clean and skeletonize, subsample points, 
    # build tangent-aware kNN MST, take its diameter as an ordered path, flag ambiguous segments, 
    # and optionally visualize results; returns masks, paths, and ambiguity diagnostics.
    rng = np.random.default_rng(seed)

    img = np.asarray(Image.open(image_path).convert("L"))
    mask = img < threshold_otsu(img)
    mask = binary_closing(mask, disk(2))
    mask = remove_small_objects(mask, min_size=200)
    mask = _largest_cc(mask)
    skel = skeletonize(mask)

    coords_rc = np.column_stack(np.where(skel))
    if len(coords_rc) < 50:
        raise RuntimeError("Skeleton too small; try adjusting threshold/cleanup.")

    coords_rc = _subsample(coords_rc, max_points=max_points, rng=rng)
    points_xy = coords_rc[:, ::-1].astype(float)  # (x,y) = (col,row)

    tangents = _estimate_tangents(points_xy, radius=tangent_radius)
    T = nx.minimum_spanning_tree(_build_knn_graph(points_xy, tangents, k=knn_k, lam=lam), weight="weight")

    diam_idx = _tree_diameter_path(T)
    diam_xy = points_xy[diam_idx]
    diam_tangents = tangents[diam_idx]

    amb = detect_ambiguity(
        skel=skel,
        ordered_xy=diam_xy,
        ordered_tangents=diam_tangents,
        junction_min_degree=4,
        junction_radius_px=4.0,
        tau_geo=6,
        tau_theta_rad=0.9,
        branch_asym_ratio=2.0,
        bfs_cap=300,
    )

    amb_mask = amb["ambiguous_mask"]
    ambiguous_count = int(amb_mask.sum())
    total = int(len(amb_mask))
    unambiguous_fraction = float((total - ambiguous_count) / max(1, total))

    if show:
        # Unordered skeleton points
        fig1, ax = plt.subplots()
        ax.imshow(img, cmap="gray")
        ax.scatter(points_xy[:, 0], points_xy[:, 1], s=8, color="deepskyblue", alpha=0.9)
        ax.set_title("Skeleton (unordered)")
        ax.set_axis_off()
        plt.show()

        # Ordered diameter path + ambiguity overlay
        fig, ax = plt.subplots()
        ax.imshow(img, cmap="gray")
        order = np.linspace(0, 1, len(diam_xy))
        sc = ax.scatter(diam_xy[:, 0], diam_xy[:, 1], c=order, cmap="viridis", vmin=0.0, vmax=1.0, s=18)
        cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Order index (normalized)")

        amb_idx = np.where(amb_mask)[0]
        if len(amb_idx):
            ax.scatter(diam_xy[amb_idx, 0], diam_xy[amb_idx, 1], s=60, marker="x", color="red")

        jxy = amb["junction_xy"]
        if jxy is not None and len(jxy):
            ax.scatter(jxy[:, 0], jxy[:, 1], s=8, alpha=0.35)

        ax.set_title("Diameter ordering colored by index (x = ambiguous region)")
        ax.set_axis_off()

        from matplotlib.lines import Line2D
        ax.legend(
            handles=[
                Line2D([0], [0], marker="o", color="w",
                       label="Diameter ordering (color = index)",
                       markerfacecolor=plt.cm.viridis(0.6), markersize=8),
                Line2D([0], [0], marker="x", color="red",
                       label="Ambiguous region", linestyle="None",
                       markersize=10, markeredgewidth=2),
            ],
            loc="lower right",
            frameon=True,
        )
        plt.savefig(r"C:\Users\phili\OneDrive\Documents\Final Project\UnKnotting-Images\Final_MST_Results\MST_Image_6.png")
        plt.show()

    return {
        "skeleton_mask": skel,
        "points_xy": points_xy,
        "mst": T,
        "diameter_path_idx": diam_idx,
        "diameter_path_xy": diam_xy,
        "ambiguity": {
            "ambiguous_indices": np.where(amb_mask)[0].tolist(),
            "ambiguous_count": ambiguous_count,
            "total_diameter_points": total,
            "unambiguous_fraction": unambiguous_fraction,
            "params": {
                "junction_min_degree": 4,
                "junction_radius_px": 4.0,
                "tau_geo": 6,
                "tau_theta_rad": 0.9,
                "branch_asym_ratio": 2.0,
                "bfs_cap": 300,
            },
        },
    }


if __name__ == "__main__":
    out = mst_unknot_order(
        image_path=r"C:\Users\phili\OneDrive\Documents\Final Project\UnKnotting-Images\Test_Images\Parasite2.png",
        max_points=2500,
        tangent_radius=10.0,
        knn_k=14,
        lam=6.0,
        seed=0,
        show=True,
    )

    total = out["ambiguity"]["total_diameter_points"]
    amb = out["ambiguity"]["ambiguous_count"]
    frac = out["ambiguity"]["unambiguous_fraction"] * 100.0
    print("Diameter path length (points):", total)
    print("Ambiguous points flagged:", amb)
    print(f"Unambiguous diameter fraction: {frac:.1f}%")

'''
Cursive1.jpg:
Diameter path length (points): 906
Ambiguous points flagged: 23
Unambiguous diameter fraction: 97.5%

Cursive2.png:
Diameter path length (points): 162
Ambiguous points flagged: 61
Unambiguous diameter fraction: 62.3%

Cursive3.png
Diameter path length (points): 334
Ambiguous points flagged: 17
Unambiguous diameter fraction: 94.9%

Cursive4.webp:
Diameter path length (points): 617
Ambiguous points flagged: 25
Unambiguous diameter fraction: 95.9%

Parasite.png:
Diameter path length (points): 145
Ambiguous points flagged: 9
Unambiguous diameter fraction: 93.8%

Parasite2.png:
Diameter path length (points): 145
Ambiguous points flagged: 9
Unambiguous diameter fraction: 93.8%
'''