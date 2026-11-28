"""Dependency-free KMeans and silhouette scoring for SIGINT ping coordinates."""
import csv as csvlib
import math
from grid import all_cells

class KMeansResult:
    def __init__(self, centers, labels):
        self.cluster_centers_, self.labels_, self.n_clusters = centers, labels, len(centers)

def _distance(a, b): return math.hypot(a[0]-b[0], a[1]-b[1])

def _kmeans(points, k, seed=0):
    # Farthest-point initialization is deterministic and avoids random restarts.
    centers = [points[seed % len(points)]]
    while len(centers) < k:
        centers.append(max(points, key=lambda p: min(_distance(p, c) for c in centers)))
    labels = [-1] * len(points)
    for _ in range(100):
        new_labels = [min(range(k), key=lambda j: _distance(p, centers[j])) for p in points]
        if new_labels == labels: break
        labels = new_labels
        for j in range(k):
            members = [p for p, label in zip(points, labels) if label == j]
            if members:
                centers[j] = (sum(p[0] for p in members)/len(members),
                               sum(p[1] for p in members)/len(members))
    return KMeansResult(centers, labels)

def _silhouette(points, labels):
    clusters = sorted(set(labels))
    if len(clusters) < 2: return -1.0
    values = []
    for i, point in enumerate(points):
        own = [j for j, label in enumerate(labels) if label == labels[i] and j != i]
        if not own: values.append(0.0); continue
        a = sum(_distance(point, points[j]) for j in own) / len(own)
        b = min(sum(_distance(point, points[j]) for j, label in enumerate(labels) if label == other)
                / sum(label == other for label in labels) for other in clusters if other != labels[i])
        values.append((b-a)/max(a, b) if max(a, b) else 0.0)
    return sum(values) / len(values)

def cluster(csv="data/sigint_pings.csv", kmax=5, seed=0):
    with open(csv, newline="", encoding="utf-8-sig") as stream:
        points = [(float(row["x"]), float(row["y"])) for row in csvlib.DictReader(stream)]
    if len(points) < 3: raise ValueError("at least 3 pings are needed for clustering")
    scores, models = {}, {}
    for k in range(2, min(kmax, len(points)-1) + 1):
        model = _kmeans(points, k, seed)
        if len(set(model.labels_)) > 1:
            scores[k] = _silhouette(points, model.labels_); models[k] = model
    if not scores: raise ValueError("pings do not form enough distinct clusters")
    best = max(scores, key=scores.get)
    model = models[best]
    sizes = [model.labels_.count(i) for i in range(best)]
    return model, scores, sizes

def file_prior(csv="data/sigint_pings.csv", sigma=1.5):
    """Return normalized cell weights from Gaussian bumps at ping centroids."""
    model, _scores, sizes = cluster(csv)
    weights = {}
    for row, col in all_cells():
        weights[(row, col)] = sum(size * math.exp(-((col-cx)**2 + (row-cy)**2)/(2*sigma**2))
                                  for (cx, cy), size in zip(model.cluster_centers_, sizes))
    total = sum(weights.values())
    return {cell: weight / total for cell, weight in weights.items()}

if __name__ == "__main__":
    model, scores, sizes = cluster()
    print("silhouette by k:", {k: round(v, 3) for k, v in scores.items()})
    print("centroids (col,row):", [[round(v, 2) for v in center] for center in model.cluster_centers_], "sizes:", sizes)
