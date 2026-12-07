"""Integra el diseño del primer avance y los dos modelos en un HTML autónomo."""
import base64
import html
import json
import re

import torch

from datos import BASE, ROOT
from common import load_model


def main():
    previous = (BASE / 'CLASIFICADOR_RESIDUOS.html').read_text(encoding='utf-8')
    original = re.search(r'<script id="cnn-model" type="application/json">(.*?)</script>', previous, re.S)
    if original is None:
        raise ValueError('El HTML del primer avance no contiene un modelo exportado.')
    model = json.loads(original[1])
    if 'thresholds' not in model or 'stage0.weight' not in model['weights']:
        raise ValueError('El HTML del primer avance debe contener la CNN de escenas.')
    initial, checkpoint = load_model()
    if checkpoint['classes'] != model['classes']:
        raise ValueError('El orden de las clases debe coincidir en las dos CNN.')
    weights = {key: base64.b64encode(value.detach().numpy().astype('<f4').tobytes()).decode('ascii')
               for key, value in initial.state_dict().items()}
    group = torch.load(ROOT / 'resultados/agrupamiento.pt', weights_only=True, map_location='cpu')
    if group['mode'] != 'textura' or len(group['mean']) != 290:
        raise ValueError('Se requiere el agrupamiento publicado con color y textura.')
    cnn = json.loads((ROOT / 'resultados/cnn.json').read_text(encoding='utf-8'))
    filters = json.loads((ROOT / 'resultados/filtro.json').read_text(encoding='utf-8'))
    payload = dict(initial=weights, floor=cnn['piso'], minimumVariation=filters['umbral'],
                   distanceReference=group['referencia_distancia'],
                   cluster=dict(mean=group['mean'].tolist(), pca=group['pca'].tolist(),
                                centroids=group['centroides'].tolist(), names=group['nombres'],
                                purity=group['pureza']))
    template = (BASE / 'src/materiales.html').read_text(encoding='utf-8')
    before, separator, _ = template.partition('function error(text=')
    if not separator:
        raise ValueError('No se encontró la sección de controles del diseño original.')
    page, replaced = re.subn(r'^const workerCode=.*\n', '', before, count=1, flags=re.M)
    if replaced != 1:
        raise ValueError('No se pudo sustituir el worker original.')
    cards = ''.join(f'<div class="material"><span class="icon"></span><div><b>{html.escape(name)}</b></div></div>'
                    for name in model['classes'])
    additions = ('<section class="mode-panel" aria-label="Modelo de reconocimiento">'
                 '<div class="tabs"><button class="tab active" data-mode="primero" aria-pressed="true">Avance 1 · Clasificación</button>'
                 '<button class="tab" data-mode="segundo" aria-pressed="false">Avance 2 · Comparación</button></div>'
                 '<a id="laboratory" href="/laboratorio" hidden>Entrenamiento y evaluación ↗</a></section>')
    page = (page.replace('<div class="workspace" id="clasificar">', '<div id="clasificar">'+additions+'</div><div class="workspace">')
            .replace('<div id="bars"></div>', '<div id="comparison" class="comparison" hidden></div><div id="bars"></div>')
            .replace('Tomar fotografía', 'Fijar fotograma').replace('id="stopCamera" hidden>Detener', 'id="centerGuide" aria-pressed="false" hidden>Encuadre central</button><button class="secondary" id="cropFrozen" hidden>Recortar fotograma</button><button class="secondary" id="stopCamera" hidden>Apagar cámara')
            .replace('<video id="video" autoplay playsinline hidden>', '<div class="video-stage" id="videoStage" hidden><video id="video" autoplay muted playsinline></video><div id="guideBox" class="guide-box" hidden aria-hidden="true"></div></div>')
            .replace('Selecciona una fotografía y pulsa<br>«Clasificar residuo» para comenzar.',
                     'Sube una foto para clasificar o activa la cámara para ver resultados en vivo.')
            .replace('El archivo HTML contiene el modelo y funciona sin conexión al subir una imagen.',
                     'Este HTML incorpora ambos modelos y analiza las imágenes sin conexión.')
            .replace('</style>', '''
.mode-panel{display:flex;gap:18px;align-items:center;justify-content:space-between;margin:0 0 16px;flex-wrap:wrap}
.mode-panel .tabs{margin:0;flex:1;max-width:530px}.mode-panel a{color:var(--green);font-size:14px}
.comparison{padding:10px 14px;margin:0 0 20px;background:#0c211a;border:1px solid var(--line);border-radius:12px}
.comparison p{margin:5px 0;color:#c9d9cc;font-size:13px}.comparison strong{color:var(--green)}
.video-stage{position:relative;display:inline-flex;max-width:100%;align-items:center;justify-content:center}
.video-stage video{display:block;max-width:100%;max-height:280px;border-radius:9px}
.guide-box{position:absolute;border:2px dashed var(--green);border-radius:10px;box-shadow:0 0 0 9999px rgba(0,0,0,.48);pointer-events:none}
.secondary[aria-pressed="true"]{background:var(--green);color:#14271b;font-weight:600}
</style>''', 1)
            .replace('/*__COUNT__*/', str(len(model['classes']))).replace('/*__CARDS__*/', cards)
            .replace('/*__ENGINE__*/', (BASE / 'src/browser_engine.js').read_text(encoding='utf-8'))
            .replace('/*__MODEL__*/', original[1])
            .replace('<script id="cnn-engine"',
                     '<script id="cluster-engine" type="text/plain">'+(ROOT/'agrupamiento_web.js').read_text(encoding='utf-8')+'</script>'
                     '<script id="cluster-model" type="application/json">'+json.dumps(payload,ensure_ascii=False).replace('<','\\u003c')+'</script>'
                     '<script id="cnn-engine"',1))
    page += (ROOT / 'reconocimiento_web.js').read_text(encoding='utf-8') + '\n</script></body></html>\n'
    output = ROOT/'interfaz.html'
    temporary = output.with_suffix('.html.tmp')
    temporary.write_text(page,encoding='utf-8')
    temporary.replace(output)
    print(output)


if __name__ == '__main__':
    main()
