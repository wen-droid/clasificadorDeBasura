"""K-means sobre descriptores visuales, sin etiquetas ni pesos preentrenados."""
import numpy as np
import torch
from PIL import Image


def descriptor(image, mode):
    if mode == "rgb":
        return np.asarray(image.resize((8, 8), Image.Resampling.BILINEAR), dtype=np.float32).ravel() / 255
    rgb = image.resize((64, 64), Image.Resampling.BILINEAR)
    gray = np.asarray(rgb.convert("L"), dtype=np.float32) / 255
    dy, dx = np.gradient(gray)
    magnitude = np.hypot(dx, dy)
    angles = np.floor((np.arctan2(dy, dx) % np.pi) * (9 / np.pi)).astype(int).clip(0, 8)
    hue, saturation, value = np.asarray(rgb.convert("HSV")).transpose(2, 0, 1)
    regions = [(slice(8, 56), slice(8, 56))]
    regions.extend((slice(y, y + 16), slice(x, x + 16)) for y in (8, 24, 40) for x in (8, 24, 40))
    parts = []
    for region in regions:
        color = np.bincount((hue[region] // 22).ravel(), weights=saturation[region].ravel(), minlength=12)
        tone = np.bincount((value[region] // 32).ravel(), minlength=8)
        texture = np.bincount(angles[region].ravel(), weights=magnitude[region].ravel(), minlength=9)
        parts.extend(np.sqrt(hist / max(hist.sum(), 1)) for hist in (color, tone, texture))
    return np.concatenate(parts).astype(np.float32)


def project(x, state):
    return (x - state["mean"]) @ state["pca"]


def distances(x, centroids):
    return (x.square().sum(1, keepdim=True) + centroids.square().sum(1) - 2 * x @ centroids.T).clamp_min(0)


def fit(x, k, seed, progress, mode, iterations=35, restarts=3):
    mean = x.mean(0)
    centered = x - mean
    _, vectors = torch.linalg.eigh(centered.T @ centered / (len(x) - 1))
    state = dict(mean=mean, pca=vectors[:, -32:].flip(1).contiguous(), mode=mode)
    x = project(x, state)
    best = None
    for restart in range(restarts):
        generator = torch.Generator().manual_seed(seed + restart)
        centers = [x[torch.randint(len(x), (), generator=generator)]]
        nearest = (x - centers[0]).square().sum(1)
        for _ in range(k - 1):
            sample = torch.multinomial(nearest, 1, generator=generator).item()
            centers.append(x[sample])
            nearest = torch.minimum(nearest, (x - x[sample]).square().sum(1))
        centroids = torch.stack(centers)
        history = []
        for step in range(1, iterations + 1):
            minima, assigned = distances(x, centroids).min(1)
            history.append(minima.mean().item())
            updated = torch.zeros_like(centroids).index_add_(0, assigned, x)
            counts = assigned.bincount(minlength=k)
            occupied = counts > 0
            updated[occupied] /= counts[occupied, None]
            updated[~occupied] = x[minima.topk(int((~occupied).sum())).indices]
            shift = (centroids - updated).square().sum().item()
            centroids = updated
            progress(dict(variante=mode, reinicio=restart + 1, iteracion=step, inercia=history[-1]))
            if shift < 1e-7:
                break
        inertia = distances(x, centroids).min(1).values.mean().item()
        if best is None or inertia < best["inercia"]:
            best = dict(inercia=inertia, historial=history, reinicio=restart + 1, centroides=centroids)
    return {**state, **best}


def asignar(features, state):
    return distances(project(features, state), state["centroides"]).min(1)


def silhouette(x, cluster):
    """Silhouette euclídea exacta sobre las muestras de validación indicadas."""
    d = torch.cdist(x, x)
    d.fill_diagonal_(0)
    n = int(cluster.max()) + 1
    masks = torch.nn.functional.one_hot(cluster, n).float()
    sizes = masks.sum(0)
    average = (d @ masks) / sizes.clamp_min(1)
    index = torch.arange(len(x))
    own_size = sizes[cluster] - 1
    a = average[index, cluster] * sizes[cluster] / own_size.clamp_min(1)
    average[:, sizes == 0] = torch.inf
    average[index, cluster] = torch.inf
    b = average.min(1).values
    values = torch.where((own_size > 0) & b.isfinite(), (b - a) / torch.maximum(a, b).clamp_min(1e-8), 0)
    return values.mean().item()


def adjusted_rand(contingency):
    def pairs(x):
        return (x * (x - 1) / 2).sum().item()

    observed = pairs(contingency.double())
    left = pairs(contingency.sum(0).double())
    right = pairs(contingency.sum(1).double())
    expected = left * right / pairs(contingency.sum().double())
    normalizer = (left + right) / 2 - expected
    return (observed - expected) / normalizer if normalizer else 1.
