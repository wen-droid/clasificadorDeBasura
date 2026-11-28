"""Ajusta la CNN del primer avance con escenas completas y objetos anotados."""
import copy
import hashlib
from collections import Counter

import torch
from torch.nn import functional as F

from common import CLASSES, ROOT, current_label, save_json
from escenas import CHECKPOINT as BASE
from materiales import augment, read_images
from objetos import ObjectCNN, calibrate, measure, predict
from preparar_fondos import CACHE

CHECKPOINT = ROOT / 'models/fondos.pt'
REPORT = ROOT / 'results/fondos.json'
EPOCHS = 16
SEED = 44


def scene_scores(probs, labels, views, sources):
    results = {}
    for kind in ('completa', 'recorte'):
        idx = [i for i, view in enumerate(views) if view == kind]
        metrics = measure(probs[idx], labels[idx])
        matrix = torch.tensor(metrics['confusion'])
        support = matrix.sum(1)
        present = support > 0
        results[kind] = dict(photos=len({sources[i] for i in idx}), views=len(idx),
                             correct=int(matrix.diag().sum()), accuracy=metrics['accuracy'],
                             mean_recall=float((matrix.diag()[present] / support[present]).mean()),
                             confusion=metrics['confusion'])
    return results


def evaluate(model, original, scenes):
    images, _, truth = original
    extra, targets, kinds, sources = scenes
    probs = predict(extra, model.probabilities)
    return dict(original=measure(predict(images, model.probabilities), truth),
                scenes=scene_scores(probs, targets, kinds, sources))


def audit_scores(model, scenes):
    x, y, kinds, sources = scenes
    return scene_scores(predict(x, model.probabilities), y, kinds, sources)


def objective(result):
    whole = result['scenes']['completa']
    crop = result['scenes']['recorte']
    return (.45 * whole['accuracy'] + .20 * whole['mean_recall'] + .10 * crop['accuracy']
            + .25 * result['original']['macro_f1'])


def balanced_objective(result):
    whole = result['scenes']['completa']
    crop = result['scenes']['recorte']
    return (.25 * whole['accuracy'] + .35 * whole['mean_recall'] + .20 * crop['mean_recall']
            + .20 * result['original']['macro_f1'])


def train_variant(original, scenes, teacher, baseline, balanced, first_model=None):
    # Semilla propia para poder repetir cada variante por separado.
    torch.manual_seed(SEED + int(balanced))
    model = ObjectCNN().to(memory_format=torch.channels_last)
    model.load_state_dict(teacher.state_dict())
    images, _, labels = original['train']
    extra, targets, kinds, _ = scenes['train']
    if not balanced:
        include = [i for i, k in enumerate(kinds) if k != 'contexto']
        extra, targets = extra[include], targets[include]
        kinds = [kinds[i] for i in include]
    view_sizes = {'completa': 20, 'recorte': 12, 'contexto': 16} if balanced else {'completa': 28, 'recorte': 28}
    original_size = 96 - sum(view_sizes.values())
    samplers = []
    for kind, size in view_sizes.items():
        mask = torch.tensor([k == kind for k in kinds])
        counts = targets[mask].bincount(minlength=len(CLASSES))
        # No repetir una única imagen con la frecuencia de toda una categoría.
        weight = counts.clamp_min(8).float().pow(-.90) if balanced else counts.clamp_min(1).float().pow(-.35)
        samplers.append((mask * weight[targets], size))

    selection = balanced_objective if balanced else objective
    best = selection(baseline)
    best_epoch = 0
    best_mix = 0.
    best_state = copy.deepcopy(teacher.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00003)
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        indices = torch.randperm(len(images))[:original_size * 48]
        for idx in indices.split(original_size):
            j = torch.cat([torch.multinomial(w, size, replacement=True) for w, size in samplers])
            x = augment(torch.cat([images[idx], extra[j]]).float() / 255)
            x = x.contiguous(memory_format=torch.channels_last)
            y = torch.cat([labels[idx], targets[j]])
            logits = model(x)
            with torch.no_grad():
                soft_targets = (teacher(x[:len(idx)]) / 2).softmax(1)
            retention = F.kl_div((logits[:len(idx)] / 2).log_softmax(1), soft_targets,
                                 reduction='batchmean') * 4
            loss = F.cross_entropy(logits, y, label_smoothing=.025) + (.6 if balanced else .35) * retention
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        model.eval()
        val = evaluate(model, original['val'], scenes['val'])
        score = selection(val)
        f1 = val['original']['macro_f1']
        whole = val['scenes']['completa']['accuracy']
        history.append(dict(epoch=epoch, loss=sum(losses)/len(losses), score=score,
                            val_original_f1=f1, val_whole_accuracy=whole,
                            val_whole_mean_recall=val['scenes']['completa']['mean_recall'],
                            val_crop_accuracy=val['scenes']['recorte']['accuracy']))
        print(f'Época {epoch}: completas={whole:.3f}, F1 original={f1:.3f}', flush=True)
        candidates = [(1., model, val)]
        if balanced:
            # Las dos redes parten de los mismos pesos. Un punto intermedio permite
            # conservar lo aprendido con ambas distribuciones sin duplicar la CNN web.
            mixed = copy.deepcopy(model)
            first_weights = first_model.state_dict()
            with torch.no_grad():
                for key, tensor in mixed.state_dict().items():
                    if tensor.is_floating_point():
                        tensor.lerp_(first_weights[key], .5)
            candidates.append((.5, mixed, evaluate(mixed, original['val'], scenes['val'])))
        for fraction, net, result in candidates:
            score = selection(result)
            if (score > best and result['original']['macro_f1'] >= baseline['original']['macro_f1'] - .025
                    and result['scenes']['completa']['accuracy'] > baseline['scenes']['completa']['accuracy']):
                best, best_epoch, best_mix = score, epoch, fraction
                best_state = copy.deepcopy(net.state_dict())
    model.load_state_dict(best_state)
    val = evaluate(model, original['val'], scenes['val'])
    return model, dict(epoch=best_epoch, training_fraction=best_mix,
                       comparison_score=balanced_objective(val), history=history)


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    data = torch.load(CACHE, map_location='cpu', weights_only=True)
    scenes = data['parts']
    original, missing = read_images()
    teacher = ObjectCNN().to(memory_format=torch.channels_last)
    previous = torch.load(BASE, map_location='cpu', weights_only=True)
    if [current_label(c) for c in previous['classes']] != CLASSES:
        raise ValueError('Las categorías del modelo de partida son incompatibles.')
    teacher.load_state_dict(previous['state_dict'])
    teacher.eval().requires_grad_(False)
    baseline = evaluate(teacher, original['val'], scenes['val'])
    best = balanced_objective(baseline)
    model = teacher
    selected, best_epoch = 'primer_avance', 0
    experiments = {}
    for name, balanced in [('inicial', False), ('balanceado', True)]:
        print('Entrenando', name, flush=True)
        candidate, info = train_variant(original, scenes, teacher, baseline, balanced, model)
        experiments[name] = info
        if info['epoch'] and info['comparison_score'] > best:
            best, model = info['comparison_score'], candidate
            selected, best_epoch = name, info['epoch']
    best_state = model.state_dict()
    val_x, _, val_y = original['val']
    sx, sy, kinds, _ = scenes['val']
    whole = [i for i, k in enumerate(kinds) if k == 'completa']
    thresholds = calibrate(torch.cat([predict(val_x, model.probabilities),
                                      predict(sx[whole], model.probabilities)]),
                           torch.cat([val_y, sy[whole]])).clamp(min=.5)
    before = evaluate(teacher, original['test'], scenes['test'])
    after = evaluate(model, original['test'], scenes['test'])
    tx, ty, kinds, paths = scenes['test']
    fresh = [i for i, p in enumerate(paths) if p.startswith('batch_15/')]
    def unseen_batch(net):
        return scene_scores(predict(tx[fresh], net.probabilities), ty[fresh],
                            [kinds[i] for i in fresh], [paths[i] for i in fresh])
    tmp = CHECKPOINT.with_suffix('.tmp')
    torch.save(dict(state_dict=best_state, classes=CLASSES, thresholds=thresholds.tolist(),
                    epoch=best_epoch), tmp)
    tmp.replace(CHECKPOINT)
    save_json(REPORT, dict(classes=CLASSES, seed=SEED, epochs=EPOCHS, selected_epoch=best_epoch,
              base_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest(),
              checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
              index_sha256=data['index_sha256'], photos=data['photos'],
              excluded_audit_similar=data['excluded_audit'],
              views={s:dict(Counter(v[2])) for s,v in scenes.items()},
              original_counts={s:len(v[0]) for s,v in original.items()}, missing_original=len(missing),
              thresholds=thresholds.tolist(), selected_variant=selected, experiments=experiments, validation_before=baseline,
              validation_after=evaluate(model, original['val'], scenes['val']),
              test_before=before, test_after=after,
              batch15_before=unseen_batch(teacher), batch15_after=unseen_batch(model),
              audit_before=audit_scores(teacher, scenes['audit']), audit_after=audit_scores(model, scenes['audit'])))
    print('Época seleccionada:', best_epoch, flush=True)


if __name__ == '__main__':
    main()
