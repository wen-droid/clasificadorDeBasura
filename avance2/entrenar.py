"""Ejecuta los experimentos del avance y guarda los resultados en una sola carpeta."""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agrupamiento import adjusted_rand, asignar, descriptor, fit, project, silhouette
from datos import BASE, CLASSES, ROOT, etiquetas, evaluacion, foto, inventario
from common import load_model, preprocess
from materiales import augment
from objetos import ObjectCNN


def guardar(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    temporary.replace(path)


def save_model(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def evento(message):
    print(json.dumps(message, ensure_ascii=True), flush=True)


def tests_agrupamiento(parts, output):
    modes = ("rgb", "textura")
    features = {mode: {} for mode in modes}
    for split, rows in parts.items():
        extracted = {mode: [] for mode in modes}
        for index, row in enumerate(rows, 1):
            image = foto(row)
            for mode in modes:
                extracted[mode].append(descriptor(image, mode))
            if index == len(rows) or index % 500 == 0:
                evento(dict(particion=split, cargadas=index, total=len(rows)))
        for mode in modes:
            features[mode][split] = torch.from_numpy(np.stack(extracted[mode]))

    results = {}
    for name, mode, k in (("rgb_10", "rgb", 10), ("textura_10", "textura", 10), ("textura_30", "textura", 30)):
        x = features[mode]
        evento(dict(configuracion=name, k=k, pca=32, reinicios=3, max_iteraciones=35, semilla=42))
        model = fit(x["train"], k, 42, evento, mode)
        val_distance, val_cluster = asignar(x["val"], model)
        _, cluster = asignar(x["test"], model)
        _, train_cluster = asignar(x["train"], model)
        n = len(CLASSES)
        # Las etiquetas se consultan después de ajustar PCA y centroides.
        counts = torch.bincount(n * val_cluster + etiquetas(parts["val"]), minlength=k*n).reshape(k, n)
        names = counts.argmax(1)
        names[counts.sum(1) == 0] = n
        contingency = torch.bincount(n * cluster + etiquetas(parts["test"]), minlength=k*n).reshape(k, n)
        results[name] = dict(
            k=k, modo=mode, iteraciones=len(model["historial"]), reinicio=model["reinicio"],
            historial=[*model["historial"], model["inercia"]], inercia=model["inercia"],
            silhouette=silhouette(project(x["val"], model), val_cluster),
            ari=adjusted_rand(contingency), contingencia=contingency.tolist(),
            tamanos_ajuste=train_cluster.bincount(minlength=k).tolist(),
            nombres=[CLASSES[i] if i < n else "Sin referencia" for i in names],
            proporcion_mayoritaria_val=(counts.max(1).values / counts.sum(1).clamp_min(1)).tolist(),
            lectura=evaluacion(names[cluster], etiquetas(parts["test"])),
        )
        if name == "textura_30":
            model.update(nombres=results[name]["nombres"],
                         pureza=results[name]["proporcion_mayoritaria_val"],
                         referencia_distancia=val_distance.quantile(.95).item())
            save_model(output / "agrupamiento.pt", model)
    return dict(variantes=results, prototipo="textura_30", pca=32, semilla=42,
                reinicios=3, max_iteraciones=35, version_python=platform.python_version(),
                version_torch=str(torch.__version__))


def muestra(rows, total, seed):
    generator = torch.Generator().manual_seed(seed)
    labels = etiquetas(rows)
    quotas = labels.bincount(minlength=len(CLASSES)).double() * total / len(rows)
    counts = quotas.floor().long()
    for i in (quotas - counts).argsort(descending=True)[:total - int(counts.sum())]:
        counts[i] += 1
    selected = []
    for i, count in enumerate(counts):
        candidates = (labels == i).nonzero().flatten()
        order = torch.randperm(len(candidates), generator=generator)[:count]
        selected.extend(rows[j] for j in candidates[order])
    return selected


@torch.inference_mode()
def inferir(model, images, flip=False):
    def predictions(x):
        logits = model(x)
        probabilities = logits.softmax(1)
        if flip:
            probabilities = (probabilities + model(x.flip([-1])).softmax(1)) / 2
        return logits, probabilities
    pairs = [predictions(batch.contiguous(memory_format=torch.channels_last)) for batch in images.split(64)]
    return tuple(torch.cat(items) for items in zip(*pairs))


def dispersion_clasificacion(probabilities, truth):
    scores, predicted = probabilities.max(1)
    correct = predicted == truth
    quantiles = torch.tensor([0., .25, .5, .75, 1.])
    return dict(
        cajas=[dict(n=int(mask.sum()), cuantiles=torch.quantile(scores[mask], quantiles).tolist())
               if mask.any() else dict(n=0, cuantiles=[]) for mask in (correct, ~correct)],
        errores_por_clase=(truth[~correct].bincount(minlength=len(CLASSES)) /
                           truth.bincount(minlength=len(CLASSES)).clamp_min(1)).tolist(),
    )


def prueba_cnn(parts, output, epochs):
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    subsets = {"train": muestra(parts["train"], 1000, 42),
               "val": muestra(parts["val"], 300, 43), "test": parts["test"]}
    images = {}
    truth = {}
    for split, rows in subsets.items():
        tensors = []
        evento(dict(particion=split, total=len(rows), cargadas=0))
        for index, row in enumerate(rows, 1):
            tensors.append(preprocess(foto(row)))
            if index == len(rows) or index % 128 == 0:
                evento(dict(particion=split, total=len(rows), cargadas=index))
        images[split] = torch.stack(tensors)
        truth[split] = etiquetas(rows)
    model = ObjectCNN().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.005)
    weights = (truth["train"].bincount().float().mean() / truth["train"].bincount()).sqrt()
    history = []
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, correct = 0., 0
        for idx in torch.randperm(len(truth["train"])).split(64):
            x = augment(images["train"][idx]).contiguous(memory_format=torch.channels_last)
            y = truth["train"][idx]
            logits = model(x)
            loss = F.cross_entropy(logits, y, weight=weights, label_smoothing=.025)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += F.cross_entropy(logits.detach(), y, reduction="sum").item()
            correct += int((logits.detach().argmax(1) == y).sum())
        model.eval()
        logits, prob = inferir(model, images["val"])
        val_loss = F.cross_entropy(logits, truth["val"]).item()
        measures = evaluacion(prob.argmax(1), truth["val"])
        record = dict(epoca=epoch, perdida_entrenamiento=loss_sum / len(truth["train"]),
                      exactitud_entrenamiento=correct / len(truth["train"]), perdida_validacion=val_loss,
                      exactitud_validacion=measures["accuracy"], f1_validacion=measures["macro_f1"])
        history.append(record)
        evento(record)
        if val_loss < best:
            best = val_loss
            selected = epoch
            state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(state)
    y = truth["test"]
    _, demo = inferir(model, images["test"])
    baseline, _ = load_model()
    _, old = inferir(baseline, images["test"])
    checkpoint = torch.load(BASE / "models/escenas.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
    _, production = inferir(model, images["test"], flip=True)
    scores, prediction = production.max(1)
    val_prob = inferir(model, images["val"], flip=True)[1]
    val_scores, val_prediction = val_prob.max(1)
    threshold = torch.tensor(checkpoint["thresholds"])
    candidates = []
    for minimum in (0., .45, .55, .65, .75):
        pred = val_prediction.masked_fill(val_scores < threshold[val_prediction].clamp_min(minimum), len(CLASSES))
        metrics = evaluacion(pred, truth["val"])
        candidates.append(dict(piso=minimum, **{key: metrics[key] for key in ("cobertura", "macro_f1", "falso_carton")}))
    eligible = [c for c in candidates if c["cobertura"] >= .9 * candidates[0]["cobertura"]]
    chosen = min(eligible, key=lambda c: (c["falso_carton"], -c["macro_f1"], c["piso"]))["piso"]
    before = prediction.masked_fill(scores < threshold[prediction], len(CLASSES))
    after = prediction.masked_fill(scores < threshold[prediction].clamp_min(chosen), len(CLASSES))
    return dict(semilla=42, lote=64, learning_rate=.0015, optimizador="AdamW", weight_decay=.005,
                label_smoothing=.025, epocas=epochs, epoca_elegida=selected, historial=history,
                subconjuntos={split: truth[split].bincount(minlength=len(CLASSES)).tolist() for split in subsets},
                manifiesto_demo={split: [r["original"] for r in subsets[split]] for split in ("train", "val")},
                cnn_inicial=evaluacion(old.argmax(1), y), cnn_demo=evaluacion(demo.argmax(1), y),
                cnn_escenas=evaluacion(prediction, y), cnn_umbral_original=evaluacion(before,y),
                cnn_umbral_ajustado=evaluacion(after,y), piso=chosen, calibracion=candidates,
                dispersion_demo=dispersion_clasificacion(demo, y))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modelo", choices=("agrupamiento", "cnn"))
    parser.add_argument("--epocas", type=int, default=20)
    parser.add_argument("--salida", type=Path, default=ROOT / "resultados")
    args = parser.parse_args()
    if not 1 <= args.epocas <= 100:
        parser.error("--epocas debe estar entre 1 y 100")
    torch.set_num_threads(4)
    args.salida.mkdir(parents=True, exist_ok=True)
    parts, audit = inventario()
    evento(audit)
    result = (tests_agrupamiento(parts, args.salida) if args.modelo == "agrupamiento"
              else prueba_cnn(parts, args.salida, args.epocas))
    guardar(args.salida / (args.modelo + ".json"), dict(clases=CLASSES, datos=audit, **result))
    evento(dict(terminado=args.modelo))


if __name__ == "__main__":
    main()
