"""Refina la CNN propia con las fotos locales del equipo (último avance).

Parte de models/objetos.pt (sin pesos externos) y continúa el entrenamiento como escenas.py:
cada lote mezcla 72 fotos del dataset original con 24 fotos extra (locales y, si está disponible, TACO).
Al final compara contra models/escenas.pt con el criterio fijado en el plan (sección 5.2):

    adoptar escenas_v2.pt solo si
      - la exactitud en la prueba local (Jhair y Milene) sube al menos 10 puntos, y
      - el F1 macro interno queda en 0,729 o más.

Salida: models/escenas_v2.pt (mismo formato que escenas.pt) y results/refinado.json.
No modifica models/escenas.pt.

Uso:
    python src/refinar.py                  # 12 épocas, con TACO si está descargado
    python src/refinar.py --sin-taco       # solo fotos locales como extra
    python src/refinar.py --epocas 20
    python src/refinar.py --dataset dataset_personal_ordenado   # carpeta por clase, sin personas
"""
import argparse
import copy
import hashlib
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from common import ROOT, CLASSES, save_json
from materiales import read_images, augment
from objetos import CHECKPOINT as BASE, ObjectCNN, calibrate, measure
from locales import local_data

ACTUAL = ROOT / 'models/escenas.pt'
CHECKPOINT = ROOT / 'models/escenas_v2.pt'
REPORT = ROOT / 'results/refinado.json'
F1_REFERENCIA = .749          # F1 macro interno de escenas.pt según el informe
MEJORA_LOCAL = .10            # +10 puntos en la prueba local
CAIDA_F1 = .02                # el F1 interno no puede bajar más de 0,02


def aumento_fuerte(x):
    """augment() del proyecto + balance de blancos por canal (celulares y laptops lo cambian)."""
    x = augment(x)
    gain = torch.empty(len(x), 3, 1, 1).uniform_(.92, 1.08)
    return (x * gain).clamp_(0, 1)


def predictor(model, device):
    @torch.inference_mode()
    def run(images):
        model.eval()
        out = []
        for batch in images.split(64):
            x = batch.float().div(255).to(device).contiguous(memory_format=torch.channels_last)
            out.append(model.probabilities(x).cpu())     # promedia con el reflejo horizontal, como escenas.py
        return torch.cat(out)
    return run


def por_persona(probs, labels, persons):
    acc = {}
    for p in sorted(set(persons)):
        idx = [i for i, q in enumerate(persons) if q == p]
        acc[p] = dict(n=len(idx), accuracy=(probs[idx].argmax(1) == labels[idx]).float().mean().item())
    return acc


def resumen(m):
    return dict(n=m['n'], accuracy=m['accuracy'], macro_f1=m['macro_f1'], confusion=m['confusion'])


def ejecutar(original, locales, info_locales, taco=None, epocas=12, seed=44, device=None, piso_f1=None):
    torch.manual_seed(seed)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    train, _, labels = original['train']
    val, _, truth = original['val']
    test, _, test_y = original['test']
    loc_train, loc_y, _, _ = locales['train']
    loc_val, loc_val_y, val_persons, _ = locales['val']
    loc_test, loc_test_y, test_persons, _ = locales['test']
    extra_taco = taco['train'][:2] if taco else None

    model = ObjectCNN().to(device).to(memory_format=torch.channels_last)
    start = torch.load(BASE, map_location='cpu', weights_only=True)
    model.load_state_dict(start['state_dict'])
    predict = predictor(model, device)

    f1_inicio = measure(predict(val), truth)['macro_f1']
    loc_inicio = (predict(loc_val).argmax(1) == loc_val_y).float().mean().item()
    mejor = f1_inicio + .45 * loc_inicio
    mejor_epoca, mejor_estado = 0, copy.deepcopy(model.state_dict())
    # Piso de F1 interno (validación) para aceptar una época: por defecto inicio − 0,018, como escenas.py.
    piso = f1_inicio - .018 if piso_f1 is None else piso_f1
    print(f'Piso de F1 interno para elegir época: {piso:.3f}'
          f' ({"regla de escenas.py" if piso_f1 is None else "fijado con --piso-f1"})', flush=True)
    print(f'Inicio (objetos.pt): F1 validación interna {f1_inicio:.3f} · exactitud validación local {loc_inicio:.3f}'
          f' · dispositivo {device}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=.00015, weight_decay=.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epocas, eta_min=.000015)
    history, inicio = [], time.time()
    for epoch in range(1, epocas + 1):
        model.train()
        loss_sum, lotes = 0., torch.randperm(len(train))[:4608].split(72)
        for idx in lotes:
            n_taco = 8 if extra_taco is not None else 0
            j = torch.randint(len(loc_train), (24 - n_taco,))
            parts_x, parts_y = [train[idx], loc_train[j]], [labels[idx], loc_y[j]]
            if n_taco:
                k = torch.randint(len(extra_taco[0]), (n_taco,))
                parts_x.append(extra_taco[0][k])
                parts_y.append(extra_taco[1][k])
            x = aumento_fuerte(torch.cat(parts_x).float() / 255)
            y = torch.cat(parts_y).to(device)
            x = x.to(device).contiguous(memory_format=torch.channels_last)
            loss = F.cross_entropy(model(x), y, label_smoothing=.025)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item()
        schedule.step()
        f1 = measure(predict(val), truth)['macro_f1']
        loc = (predict(loc_val).argmax(1) == loc_val_y).float().mean().item()
        score = f1 + .45 * loc
        history.append(dict(epoch=epoch, train_loss=loss_sum / len(lotes), val_macro_f1=f1, local_val_accuracy=loc))
        print(f'Época {epoch}: pérdida {loss_sum / len(lotes):.3f} · F1 interno {f1:.3f} · local val {loc:.3f}',
              flush=True)
        if f1 >= piso and score > mejor:     # por defecto, la misma regla de selección que escenas.py
            mejor, mejor_epoca, mejor_estado = score, epoch, copy.deepcopy(model.state_dict())

    # Modelo refinado: umbrales con validación interna + validación local (piso 0,5 como escenas.py).
    model.load_state_dict(mejor_estado)
    thresholds = calibrate(torch.cat([predict(val), predict(loc_val)]), torch.cat([truth, loc_val_y])).clamp(min=.5)
    nuevo = dict(interna=measure(predict(test), test_y), local=measure(predict(loc_test), loc_test_y))
    selectiva = measure(predict(test), test_y, thresholds)
    nuevo['selectiva'] = dict(
        resumen(selectiva),
        accepted=selectiva['accepted'],
        correct_accepted=selectiva['correct_accepted'],
    )
    nuevo['local_por_persona'] = por_persona(predict(loc_test), loc_test_y, test_persons)
    if taco:
        nuevo['taco'] = (predict(taco['test'][0]).argmax(1) == taco['test'][1]).float().mean().item()

    # Modelo actual (escenas.pt) sobre exactamente las mismas fotos.
    actual = torch.load(ACTUAL, map_location='cpu', weights_only=True)
    model.load_state_dict(actual['state_dict'])
    antes = dict(interna=measure(predict(test), test_y), local=measure(predict(loc_test), loc_test_y))
    antes['local_por_persona'] = por_persona(predict(loc_test), loc_test_y, test_persons)
    if taco:
        antes['taco'] = (predict(taco['test'][0]).argmax(1) == taco['test'][1]).float().mean().item()

    mejora = nuevo['local']['accuracy'] - antes['local']['accuracy']
    f1_minimo = round(F1_REFERENCIA - CAIDA_F1, 3)
    adoptar = mejora >= MEJORA_LOCAL and nuevo['interna']['macro_f1'] >= f1_minimo

    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT.with_suffix('.pt.tmp')
    torch.save(dict(state_dict=mejor_estado, classes=CLASSES, thresholds=thresholds.tolist(), epoch=mejor_epoca), tmp)
    tmp.replace(CHECKPOINT)
    reporte = dict(
        classes=CLASSES, seed=seed, device=device, epochs=epocas, selected_epoch=mejor_epoca,
        elapsed_seconds=round(time.time() - inicio, 1),
        base_checkpoint='models/objetos.pt', base_checkpoint_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest(),
        compared_checkpoint='models/escenas.pt', compared_sha256=hashlib.sha256(ACTUAL.read_bytes()).hexdigest(),
        checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        seleccion=dict(piso_f1_validacion=piso,
                       regla='inicio - 0,018 (escenas.py)' if piso_f1 is None else 'fijado con --piso-f1'),
        lote=dict(original=72, local=24 - (8 if taco else 0), taco=8 if taco else 0),
        aumento='augment() del proyecto + balance de blancos por canal ±8 %',
        fotos_locales=info_locales, taco_usado=bool(taco),
        inicio=dict(val_macro_f1=f1_inicio, local_val_accuracy=loc_inicio),
        history=history, thresholds=thresholds.tolist(),
        escenas_v2={k: (resumen(v) if k in ('interna', 'local') else v) for k, v in nuevo.items()},
        escenas_actual={k: (resumen(v) if isinstance(v, dict) and 'confusion' in v else v) for k, v in antes.items()},
        criterio=dict(mejora_local_minima=MEJORA_LOCAL, f1_interno_minimo=f1_minimo,
                      mejora_local=mejora, f1_interno=nuevo['interna']['macro_f1'],
                      decision='ADOPTAR escenas_v2.pt' if adoptar else 'CONSERVAR escenas.pt'))
    save_json(REPORT, reporte)

    print(f'\nÉpoca elegida: {mejor_epoca}' + (' (ninguna época superó el piso: es objetos.pt sin cambios)'
                                               if mejor_epoca == 0 else ''))
    print('\n                     escenas.pt   escenas_v2.pt')
    print(f"Prueba local (exact.)   {antes['local']['accuracy']:.3f}        {nuevo['local']['accuracy']:.3f}")
    print(f"Interna (exactitud)     {antes['interna']['accuracy']:.3f}        {nuevo['interna']['accuracy']:.3f}")
    print(f"Interna (F1 macro)      {antes['interna']['macro_f1']:.3f}        {nuevo['interna']['macro_f1']:.3f}")
    print(f"\nMejora local: {mejora * 100:+.1f} puntos (mínimo +{MEJORA_LOCAL * 100:.0f}) · "
          f"F1 interno: {nuevo['interna']['macro_f1']:.3f} (mínimo {f1_minimo})")
    print('Decisión según el plan:', reporte['criterio']['decision'], flush=True)
    return reporte


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--epocas', type=int, default=12)
    parser.add_argument('--sin-taco', action='store_true', help='No usar los recortes de TACO como extra')
    parser.add_argument('--recorte', type=float, default=.7,
                        help='Vista central adicional para las fotos locales de entrenamiento (1 = desactivar)')
    parser.add_argument('--piso-f1', type=float, default=None,
                        help='F1 interno mínimo (validación) para elegir una época; por defecto inicio − 0,018')
    parser.add_argument('--dataset', type=Path,
                        help='Carpeta con una subcarpeta por clase, p. ej. dataset_personal_ordenado')
    args = parser.parse_args()
    torch.set_num_threads(4)
    locales, info = local_data(args.recorte, args.dataset)
    print('Fotos locales:', info['fotos'], flush=True)
    taco = None
    if not args.sin_taco:
        try:
            from escenas import taco_data
            taco = taco_data()
        except FileNotFoundError as error:
            print(f'Aviso: se continúa sin TACO ({error})', flush=True)
    original, _ = read_images()
    ejecutar(original, locales, info, taco, epocas=args.epocas, piso_f1=args.piso_f1)


if __name__ == '__main__':
    main()
