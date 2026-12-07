"""Ordena y preprocesa dataset_personal manteniendo la estructura por clase.

Entrada:  dataset_personal/<clase>/<cualquier nombre>.jpg
Salida:   dataset_personal_ordenado/<clase>/<clase>_001.jpg, <clase>_002.jpg, ...
          dataset_personal_ordenado/_miniaturas/<clase>/...   (apartadas, no entran al refinamiento)
          dataset_personal_ordenado/registro.csv              (nombre original → nombre nuevo, origen)

Qué hace con cada imagen:
  - corrige la orientación del celular (EXIF), la pasa a RGB y la reduce a 640 px de lado mayor
  - la guarda como JPEG (calidad 85) sin metadatos
  - descarta duplicados exactos dentro de la misma carpeta
  - descarta las copias exactas de Garbage Classification V2 (están en data/manifest.csv):
    usarlas como "fotos locales" mezclaría entrenamiento con la validación y la prueba internas
  - aparta las miniaturas (lado mayor < 300 px), típicas de imágenes bajadas de internet

Uso (desde la raíz del repositorio, con el .venv activado):
    python organizar_dataset.py "C:\\Users\\emer6\\Downloads\\dataset_personal\\dataset_personal"
    python organizar_dataset.py <entrada> --salida <otra carpeta>
"""
import argparse
import csv
import hashlib
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
CLASES = ['baterias', 'biologico', 'carton', 'ropa', 'vidrio', 'metal', 'papel', 'plastico', 'zapatos', 'otros']
EXTENSIONES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
LADO_MAXIMO = 640
MINIATURA = 300


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('entrada', type=Path)
    parser.add_argument('--salida', type=Path, default=ROOT / 'dataset_personal_ordenado')
    args = parser.parse_args()

    desconocidas = [p.name for p in args.entrada.iterdir() if p.is_dir() and p.name not in CLASES]
    if desconocidas:
        raise SystemExit(f'Carpetas que no son clases: {desconocidas}. Renómbralas a: {", ".join(CLASES)}')
    kaggle = {}
    with (ROOT / 'data/manifest.csv').open(encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            kaggle[row['pixel_sha']] = row['split']
    if args.salida.exists():
        shutil.rmtree(args.salida)            # se regenera completa para que la numeración sea estable

    registro, resumen = [], defaultdict(Counter)
    for clase in CLASES:
        carpeta = args.entrada / clase
        archivos = sorted(p for p in carpeta.glob('*') if p.suffix.lower() in EXTENSIONES) if carpeta.is_dir() else []
        vistos, numero, numero_mini = set(), 0, 0
        for path in archivos:
            fila = dict(clase=clase, original=path.name, nuevo='', origen='', detalle='')
            try:
                with Image.open(path) as im:
                    image = ImageOps.exif_transpose(im).convert('RGB')
            except Exception as error:
                fila.update(origen='descartada', detalle=f'no se pudo abrir: {error.__class__.__name__}')
                registro.append(fila)
                resumen[clase]['no se pudo abrir'] += 1
                continue
            sha = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            if sha in kaggle:
                fila.update(origen='descartada', detalle=f'copia de Kaggle ({kaggle[sha]})')
                resumen[clase]['kaggle'] += 1
            elif sha in vistos:
                fila.update(origen='descartada', detalle='duplicada en la misma clase')
                resumen[clase]['duplicada'] += 1
            else:
                vistos.add(sha)
                if max(image.size) < MINIATURA:
                    numero_mini += 1
                    destino = args.salida / '_miniaturas' / clase / f'{clase}_m{numero_mini:03d}.jpg'
                    fila['origen'] = 'miniatura'
                else:
                    numero += 1
                    destino = args.salida / clase / f'{clase}_{numero:03d}.jpg'
                    fila['origen'] = 'foto'
                image.thumbnail((LADO_MAXIMO, LADO_MAXIMO), Image.Resampling.LANCZOS)
                destino.parent.mkdir(parents=True, exist_ok=True)
                image.save(destino, 'JPEG', quality=85, optimize=True)
                fila['nuevo'] = str(destino.relative_to(args.salida)).replace('\\', '/')
                resumen[clase][fila['origen']] += 1
            registro.append(fila)

    args.salida.mkdir(parents=True, exist_ok=True)
    with (args.salida / 'registro.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['clase', 'original', 'nuevo', 'origen', 'detalle'])
        writer.writeheader()
        writer.writerows(registro)

    columnas = ['foto', 'miniatura', 'kaggle', 'duplicada']
    print(f'{"clase":<11}' + ''.join(f'{c:>11}' for c in columnas))
    total = Counter()
    for clase in CLASES:
        total.update(resumen[clase])
        print(f'{clase:<11}' + ''.join(f'{resumen[clase][c]:>11}' for c in columnas))
    print(f'{"TOTAL":<11}' + ''.join(f'{total[c]:>11}' for c in columnas))
    if total['no se pudo abrir']:
        print(f'No se pudieron abrir {total["no se pudo abrir"]} archivos (revisa registro.csv).')
    print(f'\nListo: {total["foto"]} fotos en {args.salida}')
    print('Las miniaturas quedaron en _miniaturas/ y no entran al refinamiento; las copias de Kaggle no se copiaron.')
    pocas = [c for c in CLASES if resumen[c]['foto'] < 8]
    if pocas:
        print('Ojo, clases con menos de 8 fotos:', ', '.join(pocas))


if __name__ == '__main__':
    main()
