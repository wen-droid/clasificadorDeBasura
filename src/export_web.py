"""Exporta el último clasificador disponible a un HTML autónomo."""
import base64
import hashlib
import json
import os
import torch
from common import ROOT, current_label, load_model
from materiales import CHECKPOINT, MaterialCNN
from objetos import CHECKPOINT as OBJECT_CHECKPOINT, ObjectCNN
from escenas import CHECKPOINT as SCENE_CHECKPOINT
from fondos import CHECKPOINT as FONDOS_CHECKPOINT
from entrenar_camara import CHECKPOINT as CAMERA_CHECKPOINT


def main():
    path = next((p for p in (CAMERA_CHECKPOINT, FONDOS_CHECKPOINT, SCENE_CHECKPOINT, OBJECT_CHECKPOINT, CHECKPOINT) if p.is_file()), None)
    if path is not None:
        objects = path != CHECKPOINT
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        checkpoint['classes'] = [current_label(c) for c in checkpoint['classes']]
        model = (ObjectCNN() if objects else MaterialCNN()).eval()
        model.load_state_dict(checkpoint['state_dict'])
        tensors = {}
        for index, block in enumerate(model.blocks):
            prefix = ('stage' if objects else 'block') + str(index)
            for start in range(0, len(block), 3):
                conv = torch.nn.utils.fusion.fuse_conv_bn_eval(block[start], block[start+1])
                key = prefix if start == 0 else prefix + '.extra'
                tensors[key + '.weight'] = conv.weight
                tensors[key + '.bias'] = conv.bias
        tensors['head.weight'] = model.head[-1].weight
        tensors['head.bias'] = model.head[-1].bias
        field = 'thresholds' if objects else 'threshold'
        metadata = {field: checkpoint[field]}
        template = 'materiales.html'
    else:
        model, checkpoint = load_model()
        tensors = model.state_dict()
        metadata = {}
        template = 'web_template.html'
        path = ROOT / 'models/mejor_modelo.pt'
    locator_path = ROOT/'models/localizador.pt'
    if path in (CAMERA_CHECKPOINT, FONDOS_CHECKPOINT) and locator_path.exists():
        locator = torch.load(locator_path,map_location='cpu',weights_only=True)
        if locator['base_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('Vuelve a entrenar el localizador con los pesos vigentes.')
        tensors.update({'region.'+k:locator[k] for k in ('weight','bias')})
        metadata['regionMix'] = locator['mix']
        metadata['thresholds'] = locator['thresholds']
    adaptation_path = ROOT/'models/correcciones.pt'
    if path == CAMERA_CHECKPOINT and adaptation_path.is_file():
        adaptation = torch.load(adaptation_path,map_location='cpu',weights_only=True)
        if (adaptation['base_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()
                or not locator_path.exists()
                or adaptation['locator_sha256'] != hashlib.sha256(locator_path.read_bytes()).hexdigest()):
            raise ValueError('Vuelve a entrenar las correcciones con el clasificador y localizador vigentes.')
        tensors.update({'adapt.' + k:v for k,v in adaptation['state'].items()})
        metadata['thresholds'] = adaptation['thresholds']
        metadata['adaptation_sha256'] = hashlib.sha256(adaptation_path.read_bytes()).hexdigest()
    weights = {name: base64.b64encode(t.detach().cpu().numpy().astype('<f4').tobytes()).decode('ascii')
               for name, t in tensors.items()}
    payload = dict(classes=checkpoint['classes'], weights=weights, **metadata,
                   checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    engine = (ROOT / 'src/browser_engine.js').read_text(encoding='utf-8')
    html = (ROOT / 'src' / template).read_text(encoding='utf-8')
    if template == 'materiales.html':
        classes = checkpoint['classes'] if objects else checkpoint['classes'][:5]
        names = ''.join('<div class="material"><span class="icon"></span><div><b>' + name +
                        '</b></div></div>' for name in classes)
        html = html.replace('/*__CARDS__*/', names).replace('/*__COUNT__*/', str(len(classes)))
    output = html.replace('/*__ENGINE__*/', engine).replace('/*__MODEL__*/', json.dumps(payload,ensure_ascii=False))
    target = ROOT / 'CLASIFICADOR_RESIDUOS.html'
    temporary = target.with_suffix('.html.tmp')
    temporary.write_text(output, encoding='utf-8')
    os.replace(temporary, target)
    print('HTML generado a partir de', path.name)


if __name__ == '__main__':
    main()
