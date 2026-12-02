"""Genera pruebas en imágenes reservadas y figuras a partir de corridas reales."""
import json
import os
import tempfile

import numpy as np
import torch
from PIL import Image, ImageOps

from agrupamiento import asignar, descriptor
from datos import BASE, CLASSES, ROOT, etiquetas, foto, inventario
from common import load_model, preprocess
from objetos import ObjectCNN
from entrenar import guardar, inferir

RESULTS = ROOT / "resultados"
ABBR = ["Bat.", "Bio.", "Cart.", "Ropa", "Vid.", "Met.", "Pap.", "Plást.", "Zap.", "Otros"]
VARIACION_MINIMA = .015


def variacion(image):
    rgb = np.asarray(image.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    return float(rgb.std(axis=(0, 1)).max())


def modelos():
    original, _ = load_model()
    checkpoint = torch.load(BASE / "models/escenas.pt", weights_only=True, map_location="cpu")
    scenes = ObjectCNN().eval()
    scenes.load_state_dict(checkpoint["state_dict"])
    cnn = json.loads((RESULTS / "cnn.json").read_text(encoding="utf8"))
    cluster = torch.load(RESULTS / "agrupamiento.pt", weights_only=True, map_location="cpu")
    return original, scenes, checkpoint["thresholds"], cnn["piso"], cluster


def analizar(image, models):
    original, scenes, thresholds, floor, cluster = models
    image = ImageOps.exif_transpose(image).convert("RGB")
    variation = variacion(image)
    x = preprocess(image).unsqueeze(0)
    report = {}
    for key, model, flip in (("inicial", original, False), ("final", scenes, True)):
        prob = inferir(model, x, flip)[1][0]
        score, label = prob.max(0)
        item = dict(clase=CLASSES[label], puntuacion=score.item(), puntuaciones=prob.tolist())
        if flip:
            item.update(umbral_original=thresholds[label], umbral_ajustado=max(thresholds[label], floor),
                        sin_filtro="Aceptar" if score >= max(thresholds[label], floor) else "No concluyente",
                        decision=("Escena con muy poca variación" if variation < VARIACION_MINIMA else
                                  "Aceptar" if score >= max(thresholds[label], floor) else "No concluyente"))
        report[key] = item
    d, i = asignar(torch.from_numpy(descriptor(image, cluster["mode"])).unsqueeze(0), cluster)
    report["grupo"] = dict(numero=i.item()+1, nombre=cluster["nombres"][i], distancia=d.item(),
                           proporcion_val=cluster["pureza"][i], referencia=cluster["referencia_distancia"])
    report["variacion"] = variation
    return report


def pruebas(models):
    import matplotlib.pyplot as plt

    parts, _ = inventario()
    by_label = {label: [row for row in parts["test"] if row["label"] == label] for label in CLASSES}
    cases = []
    for name in ("Ropa", "Biológico", "Cartón", "Metal", "Plástico"):
        for row in by_label[name][0:2]:
            cases.append((row["original"], name, "Prueba interna", foto(row)))
    panel = json.loads((BASE / "data/taco/manifest.json").read_text(encoding="utf8"))["rows"]
    seen = set()
    for row in panel:
        if row["split"] != "test" or not row["whole"] or row["label"] in seen:
            continue
        seen.add(row["label"])
        with Image.open(BASE / row["path"]) as image:
            cases.append((row["source"], CLASSES[row["label"]], "TACO prueba externa, foto completa", image.convert("RGB")))
    cases.append(("fondo_uniforme", "Sin objeto", "Control sintético", Image.new("RGB", (256, 192), "#a98164")))
    cases.append(("fondo_gris", "Sin objeto", "Control sintético", Image.new("RGB", (256, 192), "#999999")))
    rows = []
    for filename, expected, origin, image in cases:
        rows.append(dict(archivo=filename, esperado=expected, origen=origin, **analizar(image, models)))
    guardar(RESULTS / "casos.json", rows)
    filtered = [r["original"] for r in parts["test"] if variacion(foto(r)) < VARIACION_MINIMA]
    guardar(RESULTS / "filtro.json", dict(umbral=VARIACION_MINIMA, n_prueba=len(parts["test"]),
                                         imagenes_validas_filtradas=filtered))
    fig, axes = plt.subplots((len(cases)+3)//4, 4, figsize=(9, (len(cases)+3)//4 * 2.05))
    for ax, (filename, expected, _, image) in zip(axes.flat, cases):
        ax.imshow(image)
        ax.set_title(f"{expected}\n{filename.rsplit('/',1)[-1]}", fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "muestras.png", dpi=170)
    plt.close(fig)


def heatmap(ax, matrix, ylabel, xlabel, ylabels, xlabels, title):
    ax.imshow(matrix, cmap="Blues", aspect="auto")
    ax.set(xticks=range(len(xlabels)), yticks=range(len(ylabels)), xticklabels=xlabels, yticklabels=ylabels,
           xlabel=xlabel, ylabel=ylabel, title=title)
    ax.tick_params(axis="both", labelsize=7)
    for (i, j), n in np.ndenumerate(matrix):
        ax.text(j, i, str(n), ha="center", va="center", fontsize=6, color="white" if n > matrix.max()*.58 else "#172a3b")


def graficas():
    import matplotlib.pyplot as plt

    cnn = json.loads((RESULTS / "cnn.json").read_text(encoding="utf8"))
    unsup = json.loads((RESULTS / "agrupamiento.json").read_text(encoding="utf8"))["variantes"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    rows = cnn["historial"]
    for ax, fields, title in ((axes[0], ("perdida_entrenamiento", "perdida_validacion"), "Entropía cruzada"),
                               (axes[1], ("exactitud_entrenamiento", "exactitud_validacion", "f1_validacion"), "Exactitud y F1 macro")):
        for field, label in zip(fields, ("Entrenamiento", "Validación", "F1 macro de validación")):
            ax.plot([r["epoca"] for r in rows], [r[field] for r in rows], label=label)
        ax.axvline(cnn["epoca_elegida"], color="#333", linestyle=":")
        ax.set(xlabel="Época", title=title)
        ax.grid(alpha=.22)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "curvas_cnn.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.3))
    heatmap(ax, np.array(cnn["cnn_demo"]["confusion"])[:, :10], "Clase real", "Predicción", ABBR, ABBR,
            "CNN de demostración · 1.840 imágenes de prueba")
    fig.tight_layout()
    fig.savefig(RESULTS / "matriz_cnn.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for ax, title, variant in zip(axes, ("RGB · k=10", "Textura y color · k=10", "Textura y color · k=30"), unsup.values()):
        ax.plot(range(len(variant["historial"])), variant["historial"], color="#12646c")
        ax.set(xlabel="Actualizaciones", ylabel="Inercia media", title=title)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(RESULTS / "inercia.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.6))
    matrix = np.array(unsup["textura_30"]["contingencia"]).T
    heatmap(ax, matrix, "Clase real", "Grupo asignado", ABBR, range(1, 31), "Distribución de clases por grupo en prueba")
    fig.tight_layout()
    fig.savefig(RESULTS / "grupos.png", dpi=170)
    plt.close(fig)


def dispersion_cnn(scenes):
    import matplotlib.pyplot as plt

    parts, _ = inventario()
    test = parts["test"]
    truth = etiquetas(test)
    images = torch.stack([preprocess(foto(row)) for row in test])
    scores, labels = inferir(scenes, images, flip=True)[1].max(1)
    correct = labels == truth
    values = [scores[correct].numpy(), scores[~correct].numpy()]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].boxplot(values)
    axes[0].set(xticks=[1, 2], xticklabels=["Aciertos", "Errores"], ylabel="Puntaje máximo", ylim=(0, 1.04),
                title="Puntajes de la CNN de escenas")
    counts = truth[~correct].bincount(minlength=len(CLASSES)).numpy()
    totals = truth.bincount(minlength=len(CLASSES)).numpy()
    axes[1].bar(ABBR, 100 * counts / totals, color="#12646c")
    axes[1].tick_params(axis="x", labelrotation=45, labelsize=8)
    axes[1].set(ylabel="Errores sobre la clase real (%)", title="Tasa de error por clase")
    fig.tight_layout()
    fig.savefig(RESULTS / "dispersion_cnn.png", dpi=170)
    plt.close(fig)
    guardar(RESULTS / "dispersion_cnn.json", dict(
        aciertos=int(correct.sum()), errores=int((~correct).sum()), errores_por_clase=counts.tolist(),
        cuartiles=[np.quantile(group, [.25, .5, .75]).tolist() for group in values]))


if __name__ == "__main__":
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix="residuos_matplotlib_") as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        os.environ.setdefault("MPLBACKEND", "Agg")
        models = modelos()
        pruebas(models)
        graficas()
        dispersion_cnn(models[1])
