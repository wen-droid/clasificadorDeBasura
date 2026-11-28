"""Prepara vistas desde las fotos locales y las anotaciones oficiales de TACO."""
import hashlib
import json
import random
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageOps
import torch

from common import ROOT, SIZE
from preparar_escenas import CATEGORIES

FOLDER = ROOT / 'data/archive/data_basuraConFondos'
INDEX = ROOT / 'data/taco/annotations.json'
CACHE = ROOT / 'data/taco/fondos.pt'
# Sólo se añaden materiales identificables por la etiqueta de TACO.
LABELS = {**CATEGORIES, **dict.fromkeys([22, 37, 38, 39, 41, 44, 46, 48, 49, 55, 57], 7),
          50: 5, 31: 6, 56: 6, 59: 9}


def partition(source):
    batch = int(source.split('/')[0].split('_')[1])
    if batch == 8:
        return 'demo'
    if batch in (5, 13):
        return 'val'
    if batch in (9, 10, 15):
        return 'test'
    return 'train'


def resized(image):
    return np.asarray(ImageOps.pad(image, (SIZE, SIZE), Image.Resampling.BILINEAR,
                                   color=(128, 128, 128)))


def context_box(ann, anns, width, height):
    x, y, bw, bh = ann['bbox']
    rng = random.Random(ann['id'])
    side = max(bw, bh) * rng.uniform(2.5, 5)
    left = max(0, int(x - rng.uniform(.25, .75) * (side - bw)))
    top = max(0, int(y - rng.uniform(.25, .75) * (side - bh)))
    right, bottom = min(width, int(left+side)), min(height, int(top+side))
    if (right-left)*(bottom-top) < 3*bw*bh:
        return None
    for other in anns:
        if LABELS.get(other['category_id']) == LABELS[ann['category_id']]:
            continue
        ox, oy, ow, oh = other['bbox']
        if ox < right and ox+ow > left and oy < bottom and oy+oh > top:
            return None
    return left, top, right, bottom


def main():
    previous = json.loads((ROOT / 'data/taco/manifest.json').read_text(encoding='utf8'))
    content = INDEX.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != previous['index_sha256']:
        raise ValueError('Las anotaciones no coinciden con el índice oficial del primer avance.')
    for row in previous['rows']:
        if row['split'] != partition(row['source']):
            raise ValueError(f"Partición histórica incompatible: {row['source']}")
    data = json.loads(content)
    annotations = defaultdict(list)
    for ann in data['annotations']:
        annotations[ann['image_id']].append(ann)
    parts = {s: [] for s in ('train', 'val', 'test', 'audit')}
    photos = Counter()
    seen_urls = {}
    seen_pixels = {}
    seen_hashes = set()
    excluded_audit = []
    # Evalúa el lote adicional al final para retirar copias de cualquier otro lote.
    def difference_hash(whole):
        tiny = np.asarray(Image.fromarray(whole).convert('L').resize((9, 8)))
        return int.from_bytes(np.packbits(tiny[:, 1:] > tiny[:, :-1]).tobytes(), 'big')
    with Image.open(FOLDER / 'batch_8/000007.jpg') as demo:
        demo_hash = difference_hash(resized(ImageOps.exif_transpose(demo).convert('RGB')))
    for info in sorted(data['images'], key=lambda row: partition(row['file_name']) == 'demo'):
        source = info['file_name']
        split = partition(source)
        url = info.get('flickr_url')
        if url and seen_urls.setdefault(url, split) != split:
            raise ValueError(f'Foto compartida entre lotes: {source}')
        anns = annotations[info['id']]
        if source == 'batch_8/000007.jpg' or not anns:
            continue
        if split == 'demo':
            split = 'audit'
        with Image.open(FOLDER / source) as raw:
            image = ImageOps.exif_transpose(raw).convert('RGB')
        w, h = image.size
        if (w, h) != (info['width'], info['height']):
            raise ValueError(f'Dimensiones incompatibles con las anotaciones: {source}')
        whole = resized(image)
        fingerprint = hashlib.sha256(whole.tobytes()).digest()
        dhash = difference_hash(whole)
        if split == 'audit' and ((dhash ^ demo_hash).bit_count() <= 4 or
                                 any((dhash ^ other).bit_count() <= 4 for other in seen_hashes)):
            excluded_audit.append(source)
            continue
        if seen_pixels.setdefault(fingerprint, split) != split:
            raise ValueError(f'Imagen repetida entre particiones: {source}')
        seen_hashes.add(dhash)
        labels = {LABELS.get(ann['category_id']) for ann in anns}
        views = []
        # La escena completa exige consenso incluso entre los objetos pequeños.
        if len(labels) == 1 and None not in labels:
            views.append((whole, next(iter(labels)), 'completa', source))
        for ann in anns:
            label = LABELS.get(ann['category_id'])
            x, y, bw, bh = ann['bbox']
            if label is None or min(bw, bh) < 20:
                continue
            margin = .22 * max(bw, bh)
            box = (max(0, int(x-margin)), max(0, int(y-margin)),
                   min(w, int(x+bw+margin+1)), min(h, int(y+bh+margin+1)))
            views.append((resized(image.crop(box)), label, 'recorte', source))
            if split == 'train':
                wider = context_box(ann, anns, w, h)
                if wider:
                    views.append((resized(image.crop(wider)), label, 'contexto', source))
        if views:
            photos[split] += 1
            parts[split].extend(views)
    tensors = {}
    for split, views in parts.items():
        images, labels, kinds, sources = zip(*views)
        tensors[split] = (torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2),
                          torch.tensor(labels), list(kinds), list(sources))
        print(split, photos[split], dict(Counter(kinds)), flush=True)
    tmp = CACHE.with_suffix('.tmp')
    torch.save(dict(parts=tensors, photos=dict(photos), index_sha256=digest,
                    excluded_audit=excluded_audit), tmp)
    tmp.replace(CACHE)


if __name__ == '__main__':
    main()
