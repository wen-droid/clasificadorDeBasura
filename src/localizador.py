"""Aprende la caja del residuo principal con anotaciones de TACO y la CNN propia."""
import hashlib
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

from common import CLASSES, ROOT, manifest_rows, save_json
from fondos import CHECKPOINT as SCENES
from entrenar_camara import CHECKPOINT as CAMERA
from objetos import ObjectCNN, calibrate, predict
from preparar_fondos import CACHE, FOLDER, INDEX, resized

CHECKPOINT = ROOT / 'models/localizador.pt'


def features(model, batch):
    for block in model.blocks:
        batch = F.max_pool2d(block(batch), 2)
    return batch.flatten(1)


def rect(box, width, height):
    cx, cy, bw, bh = box
    # Incluye un margen para evitar cortar el objeto al aproximar su posición.
    bw = min(1., max(.25, bw*1.45))
    bh = min(1., max(.25, bh*1.45))
    left = max(0., min(1.-bw, cx-bw/2))
    top = max(0., min(1.-bh, cy-bh/2))
    x, y = int(left*width), int(top*height)
    return x, y, min(width,max(x+1,round((left+bw)*width))), min(height,max(y+1,round((top+bh)*height)))


def iou(pred, truth):
    def corners(box):
        return box[:,:2]-box[:,2:]/2, box[:,:2]+box[:,2:]/2
    a,b = corners(pred)
    c,d = corners(truth)
    overlap = (torch.minimum(b,d)-torch.maximum(a,c)).clamp_min(0).prod(1)
    return (overlap / (pred[:,2:].prod(1)+truth[:,2:].prod(1)-overlap).clamp_min(1e-6)).mean().item()


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    base = CAMERA if CAMERA.is_file() else SCENES
    model = ObjectCNN().eval()
    model.load_state_dict(torch.load(base,weights_only=True)['state_dict'])
    index = json.loads(INDEX.read_bytes())
    boxes = defaultdict(list)
    for ann in index['annotations']:
        boxes[ann['image_id']].append(ann['bbox'])
    targets = {}
    for image in index['images']:
        if boxes[image['id']]:
            x,y,w,h = max(boxes[image['id']],key=lambda b:b[2]*b[3])
            iw,ih = image['width'],image['height']
            targets[image['file_name']] = [(x+w/2)/iw,(y+h/2)/ih,w/iw,h/ih]
    cached = torch.load(CACHE,weights_only=True)['parts']
    groups = {}
    for split,(images,labels,kinds,paths) in cached.items():
        rows = [i for i,k in enumerate(kinds) if k=='completa']
        names = [paths[i] for i in rows]
        x = images[rows].float()/255
        f = torch.cat([features(model,b) for b in x.split(64)])
        groups[split] = (x,labels[rows],names,f,torch.tensor([targets[n] for n in names]))
    x,_,_,f,y = groups['train']
    flip = y.clone()
    flip[:,0] = 1-y[:,0]
    f = torch.cat([f]+[features(model,b.flip([-1])) for b in x.split(64)])
    y = torch.cat([y,flip])
    mu = f.mean(0)
    scale = f.std(0).clamp_min(.01)
    z = (f-mu)/scale
    gram = z.T @ z
    best = -1
    for penalty in (50., 200., 800., 3200.):
        w = torch.linalg.solve(gram+penalty*torch.eye(len(mu)), z.T@(y-y.mean(0))) / scale[:,None]
        bias = y.mean(0)-mu@w
        vf,vy = groups['val'][3:]
        score = iou((vf@w+bias).clamp(.01,1),vy)
        if score>best:
            best, weight, intercept = score,w.clone(),bias.clone()
    def probabilities(split):
        x,labels,names,f,truth = groups[split]
        boxes = (f@weight+intercept).clamp(.01,1)
        crops = []
        for name,box in zip(names,boxes.tolist()):
            with Image.open(FOLDER/name) as raw:
                im = ImageOps.exif_transpose(raw).convert('RGB')
                crops.append(resized(im.crop(rect(box,*im.size))))
        batch = torch.from_numpy(np.stack(crops)).permute(0,3,1,2)
        whole = torch.cat([model.probabilities(b) for b in x.split(64)])
        return whole, predict(batch,model.probabilities), labels, iou(boxes,truth)
    def original_probabilities(split):
        images,paths,labels = [],[],[]
        for row in manifest_rows():
            if row['split'] != split:
                continue
            source = Path(row['original'])
            path = ROOT/'data/archive/data'/source.parent.name/source.name
            if not path.exists():
                continue
            with Image.open(path) as raw:
                images.append(resized(ImageOps.exif_transpose(raw).convert('RGB')))
            paths.append(path)
            labels.append(CLASSES.index(row['label']))
        batch = torch.from_numpy(np.stack(images)).permute(0,3,1,2)
        whole = predict(batch,model.probabilities)
        boxes = torch.cat([features(model,b.float()/255) for b in batch.split(64)])@weight+intercept
        crops = []
        for path,box in zip(paths,boxes.clamp(.01,1).tolist()):
            with Image.open(path) as raw:
                im = ImageOps.exif_transpose(raw).convert('RGB')
                crops.append(resized(im.crop(rect(box,*im.size))))
        xb = torch.from_numpy(np.stack(crops)).permute(0,3,1,2)
        return whole,predict(xb,model.probabilities),torch.tensor(labels)
    taco_val = probabilities('val')
    original_val = original_probabilities('val')
    def validation_loss(mix):
        total = 0.
        for whole,region,labels in (taco_val[:3],original_val):
            scores = (1-mix)*whole + mix*region
            total += F.nll_loss(scores.clamp_min(1e-9).log(),labels).item()
        return total
    mix = min((0.,.15,.25,.5,.75),key=validation_loss)
    val_scores = torch.cat([a*(1-mix)+b*mix for a,b,_ in (taco_val[:3],original_val)])
    thresholds = calibrate(val_scores,torch.cat([taco_val[2],original_val[2]])).clamp(min=.5)
    report = dict(train_photos=len(groups['train'][0]),mix=mix)
    for split in ('val','test','audit'):
        whole,region,labels,overlap = taco_val if split=='val' else probabilities(split)
        scores = whole*(1-mix)+region*mix
        report[split] = dict(n=len(labels),whole_correct=int((whole.argmax(1)==labels).sum()),
                             auto_correct=int((scores.argmax(1)==labels).sum()),mean_iou=overlap)
    whole,region,labels = original_probabilities('test')
    scores = whole*(1-mix)+region*mix
    report['original_test'] = dict(n=len(labels),whole_correct=int((whole.argmax(1)==labels).sum()),
                                    auto_correct=int((scores.argmax(1)==labels).sum()))
    save_json(ROOT/'results/localizador.json',report)
    torch.save(dict(weight=weight.T.contiguous(),bias=intercept,mix=mix,thresholds=thresholds.tolist(),
                    base_sha256=hashlib.sha256(base.read_bytes()).hexdigest()),CHECKPOINT)
    print(report)


if __name__=='__main__':
    main()
