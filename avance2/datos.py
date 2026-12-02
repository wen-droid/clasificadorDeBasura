"""Acceso de solo lectura al conjunto y al código del primer avance."""
import csv
import hashlib
import os
import sys
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
parent = ROOT.parent
default_base = parent if (parent / "src/common.py").is_file() else parent / "avance1/clasificadorDeBasura"
BASE = Path(os.environ.get("AVANCE1_DIR", default_base)).resolve()
sys.path.insert(0, str(BASE / "src"))
from common import CLASSES, original_image_path


def inventario():
    manifest = BASE / "data/manifest.csv"
    exclusions = set((BASE / "data/exclusiones_primer_avance.txt").read_text(encoding="utf8").splitlines())
    with manifest.open(encoding="utf8", newline="") as source:
        rows = list(csv.DictReader(source))
    parts = {split: [] for split in ("train", "val", "test")}
    groups = {}
    for row in rows:
        split = row["split"]
        if groups.setdefault(row["group"], split) != split:
            raise ValueError("El manifiesto contiene grupos compartidos entre particiones.")
        if row["original"] not in exclusions:
            parts[split].append(row)
    report = {
        "registradas": len(rows),
        "presentes": sum(original_image_path(BASE, row["original"]) is not None for row in rows),
        "exclusiones_historicas": len(rows) - sum(map(len, parts.values())),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "por_clase": {split: dict(Counter(row["label"] for row in part)) for split, part in parts.items()},
        "particiones": {split: len(part) for split, part in parts.items()},
    }
    return parts, report


def foto(row):
    path = original_image_path(BASE, row["original"])
    if path is None:
        raise FileNotFoundError(row["original"])
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def etiquetas(rows):
    return torch.tensor([CLASSES.index(row["label"]) for row in rows])


def evaluacion(pred, truth):
    """Una columna adicional registra rechazos y cuenta como error global."""
    n = len(CLASSES)
    matrix = torch.bincount((n + 1) * truth + pred, minlength=n * (n + 1)).reshape(n, n + 1)
    right = matrix.diag().double()
    precision = right / matrix.sum(0)[:n].clamp_min(1)
    recall = right / matrix.sum(1).clamp_min(1)
    f1 = 2 * right / (matrix.sum(0)[:n] + matrix.sum(1)).clamp_min(1)
    return dict(
        n=len(truth), accuracy=(right.sum() / len(truth)).item(),
        macro_f1=f1.mean().item(), macro_recall=recall.mean().item(), confusion=matrix.tolist(),
        cobertura=(pred < n).double().mean().item(),
        falso_carton=int(matrix[:, 2].sum() - matrix[2, 2]),
        por_clase=[dict(clase=name, n=int(matrix[i].sum()), aciertos=int(right[i]),
                        precision=float(precision[i]), sensibilidad=float(recall[i]), f1=float(f1[i]))
                   for i, name in enumerate(CLASSES)],
    )
