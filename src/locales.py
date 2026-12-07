"""Carga las fotos locales del equipo con el mismo preprocesamiento que common.preprocess.

Estructura esperada (protocolo del último avance):
    data/local/<persona>/<clase>/<persona>_<clase>_NN.jpg
    clases sin tilde: baterias biologico carton ropa vidrio metal papel plastico zapatos otros

Partición por persona (decisión 1.5 del plan):
    entrenamiento = wendy, nicole, keyla, derek, emerson · validación = yadira · prueba = jhair, milene
Si existe data/local/manifest.csv (path, label, person, split), se usa ese archivo en lugar de las carpetas.

Revisión rápida:
    python src/locales.py
"""
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from common import ROOT, CLASSES, SIZE

LOCAL = ROOT / 'data/local'
MANIFEST = LOCAL / 'manifest.csv'
CARPETAS = dict(baterias='Baterías', biologico='Biológico', carton='Cartón', ropa='Ropa', vidrio='Vidrio',
                metal='Metal', papel='Papel', plastico='Plástico', zapatos='Zapatos', otros='Otros residuos')
PARTICION = dict(wendy='train', nicole='train', keyla='train', derek='train', emerson='train',
                 yadira='val', jhair='test', milene='test')
EXTENSIONES = {'.jpg', '.jpeg', '.png'}


def convertir(image, recorte=1.):
    """Igual que common.preprocess (orientación EXIF, relleno gris a 96×96), pero en uint8.

    recorte < 1 toma primero el centro de la foto (p. ej. .7 = 70 % central), como el encuadre central
    de la cámara. Solo se usa como vista adicional de entrenamiento.
    """
    image = ImageOps.exif_transpose(image).convert('RGB')
    if recorte < 1:
        w, h = image.size
        cw, ch = int(w * recorte), int(h * recorte)
        left, top = (w - cw) // 2, (h - ch) // 2
        image = image.crop((left, top, left + cw, top + ch))
    image = ImageOps.pad(image, (SIZE, SIZE), method=Image.Resampling.BILINEAR, color=(128, 128, 128))
    return np.array(image, dtype=np.uint8)


def filas():
    """Lista de fotos con su clase, persona y partición."""
    if MANIFEST.is_file():
        with MANIFEST.open(encoding='utf-8') as stream:
            rows = [dict(path=ROOT / r['path'].replace('\\', '/'), label=r['label'], person=r['person'].strip().lower(), split=r['split'].strip())
                    for r in csv.DictReader(stream)]
        for r in rows:
            if r['label'] in CARPETAS:            # el manifiesto puede usar el nombre de carpeta
                r['label'] = CARPETAS[r['label']]
            if r['label'] not in CLASSES or r['split'] not in ('train', 'val', 'test'):
                raise ValueError(f'Fila inválida en manifest.csv: {r}')
        return rows, 'manifest.csv'
    rows = []
    for person_dir in sorted(p for p in LOCAL.glob('*') if p.is_dir()):
        person = person_dir.name.lower()
        if person not in PARTICION:
            print(f'Aviso: se ignora la carpeta {person_dir.name} (no está en la partición del plan)')
            continue
        for class_dir in sorted(p for p in person_dir.glob('*') if p.is_dir()):
            if class_dir.name not in CARPETAS:
                raise ValueError(f'Carpeta de clase desconocida: {class_dir}. Usa: {", ".join(CARPETAS)}')
            for path in sorted(class_dir.glob('*')):
                if path.suffix.lower() in EXTENSIONES:
                    rows.append(dict(path=path, label=CARPETAS[class_dir.name], person=person,
                                     split=PARTICION[person]))
    return rows, 'carpetas'


def huella(path):
    """dHash de 64 bits: tolera recompresión y cambio de tamaño, no así otra toma del mismo objeto."""
    with Image.open(path) as im:
        gray = np.asarray(ImageOps.exif_transpose(im).convert('L').resize((9, 8), Image.Resampling.LANCZOS),
                          dtype=np.int16)
    bits = (gray[:, 1:] > gray[:, :-1]).ravel()
    return int(''.join('1' if b else '0' for b in bits), 2)


def casi_igual(a, b, distancia=6):
    return bin(a ^ b).count('1') <= distancia


def filas_dataset(dataset, seed=42):
    """Carpeta con una subcarpeta por clase y sin carpetas por persona (p. ej. dataset_personal_ordenado).

    Si en data/local/ hay fotos de jhair o milene (la prueba del plan), esas son la prueba y el dataset se
    reparte 80/20 en entrenamiento/validación por clase. Si no, el dataset se reparte 70/15/15 por clase.
    Las carpetas que empiezan con «_» (p. ej. _miniaturas) se ignoran.
    """
    import random
    prueba = [r for r in (filas()[0] if LOCAL.is_dir() else []) if r['split'] == 'test']
    rng = random.Random(seed)
    rows = []
    for class_dir in sorted(p for p in Path(dataset).glob('*') if p.is_dir() and not p.name.startswith('_')):
        if class_dir.name not in CARPETAS:
            raise ValueError(f'Carpeta de clase desconocida: {class_dir}. Usa: {", ".join(CARPETAS)}')
        fotos = sorted(p for p in class_dir.glob('*') if p.suffix.lower() in EXTENSIONES)
        rng.shuffle(fotos)
        n = len(fotos)
        n_val = max(1, round(n * (.2 if prueba else .15))) if n >= 3 else 0
        n_test = 0 if prueba else (max(1, round(n * .15)) if n >= 3 else 0)
        for i, path in enumerate(fotos):
            split = 'test' if i < n_test else 'val' if i < n_test + n_val else 'train'
            rows.append(dict(path=path, label=CARPETAS[class_dir.name], person='dataset', split=split))
    if prueba:
        en_prueba = [huella(r['path']) for r in prueba]
        antes = len(rows)
        rows = [r for r in rows if not any(casi_igual(huella(r['path']), h) for h in en_prueba)]  # nada de la prueba entra
        if antes != len(rows):
            print(f'Aviso: se quitaron {antes - len(rows)} fotos del dataset que también están en la prueba')
        rows += prueba
    return rows, f'dataset {Path(dataset).name}' + (' + prueba por persona' if prueba else ' (reparto 70/15/15)')


def local_data(recorte_entrenamiento=.7, dataset=None):
    """Devuelve {split: (imágenes uint8 N×3×96×96, etiquetas, personas, vistas)} y un resumen.

    En entrenamiento se agrega una segunda vista con el centro de la foto (recorte_entrenamiento);
    validación y prueba usan solo la foto completa, igual que la evaluación de la interfaz.
    """
    rows, origen = filas_dataset(dataset) if dataset else filas()
    if not rows:
        raise FileNotFoundError(f'No hay fotos en {LOCAL}. Copia las carpetas data/local/<persona>/<clase>/.')
    parts, faltan = {}, []
    for split in ('train', 'val', 'test'):
        images, labels, persons, views = [], [], [], []
        for row in rows:
            if row['split'] != split:
                continue
            if not row['path'].is_file():
                faltan.append(str(row['path']))
                continue
            with Image.open(row['path']) as im:
                vistas = [('completa', 1.)]
                if split == 'train' and recorte_entrenamiento < 1:
                    vistas.append(('centro', recorte_entrenamiento))
                for vista, recorte in vistas:
                    images.append(convertir(im, recorte))
                    labels.append(CLASSES.index(row['label']))
                    persons.append(row['person'])
                    views.append(vista)
        if not images:
            raise ValueError(f'La partición {split} no tiene fotos locales. Revisa quién subió sus carpetas.')
        parts[split] = (torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous(),
                        torch.tensor(labels), persons, views)
    if faltan:
        raise FileNotFoundError(f'Faltan {len(faltan)} fotos del manifiesto. Primera: {faltan[0]}')
    resumen = dict(origen=origen, recorte_entrenamiento=recorte_entrenamiento,
                   fotos={s: sum(v == 'completa' for v in parts[s][3]) for s in parts},
                   vistas={s: len(parts[s][1]) for s in parts},
                   personas={s: dict(Counter(p for p, v in zip(parts[s][2], parts[s][3]) if v == 'completa'))
                             for s in parts},
                   por_clase={s: {CLASSES[k]: n for k, n in sorted(Counter(
                       int(y) for y, v in zip(parts[s][1], parts[s][3]) if v == 'completa').items())}
                       for s in parts})
    return parts, resumen


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, help='Carpeta con una subcarpeta por clase (sin personas)')
    _, resumen = local_data(dataset=parser.parse_args().dataset)
    print(json.dumps(resumen, ensure_ascii=False, indent=2))
