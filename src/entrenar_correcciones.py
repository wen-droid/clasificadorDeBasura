"""Aprende correcciones supervisadas a partir de objetos RGBA con su etiqueta."""
import copy
import hashlib
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

from common import CLASSES, ROOT, manifest_rows, save_json
from entrenar_camara import CHECKPOINT as BASE
from entrenar_encuadre import features
from localizador import CHECKPOINT as LOCATOR, rect
from materiales import read_images
from objetos import ObjectCNN, calibrate
from preparar_fondos import CACHE, FOLDER, resized

CHECKPOINT = ROOT/'models/correcciones.pt'
LABELS = {'zapatos': 'Zapatos', 'papel': 'Papel', 'plastico': 'Plástico'}


class CorrectionHead(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.residual = nn.Sequential(nn.Linear(base.in_features, 64), nn.ReLU(), nn.Linear(64,len(CLASSES)))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x):
        return self.base(x) + self.residual(x)


def load_cutouts():
    objects = []
    for folder,label in LABELS.items():
        for path in sorted((ROOT/'data/correcciones'/folder).glob('*.png')):
            with Image.open(path) as image:
                if image.mode != 'RGBA':
                    raise ValueError(f'Se necesita transparencia: {path.name}')
                objects.append((image.copy(), CLASSES.index(label)))
    if set(y for _,y in objects) != {CLASSES.index(c) for c in LABELS.values()}:
        raise ValueError('Faltan objetos etiquetados en data/correcciones.')
    return objects


def compose(objects, backgrounds, count, seed):
    rng = random.Random(seed)
    images, labels = [], []
    for i in range(count):
        obj, label = objects[i % len(objects)]
        angle = rng.uniform(-28,28)
        obj = obj.rotate(angle, Image.Resampling.BICUBIC, expand=True)
        obj = obj.crop(obj.getbbox())
        if rng.random()<.5:
            obj = ImageOps.mirror(obj)
        w,h = rng.choice([(160,120),(120,160),(160,80),(160,64),(120,120)])
        scale = rng.uniform(.47,1.05)*min(w/obj.width,h/obj.height)
        obj = obj.resize((max(1,round(obj.width*scale*rng.uniform(.84,1.16))),
                          max(1,round(obj.height*scale))),Image.Resampling.LANCZOS)
        bg = Image.fromarray(backgrounds[rng.randrange(len(backgrounds))].permute(1,2,0).numpy())
        side = rng.randint(34,90)
        bx,by = rng.randrange(97-side),rng.randrange(97-side)
        bg = bg.crop((bx,by,bx+side,by+side)).resize((w,h),Image.Resampling.BILINEAR)
        offset = tuple(round((a-b)*rng.uniform(.12,.88)) for a,b in zip(bg.size,obj.size))
        bg.paste(obj,offset,obj)
        bg = ImageEnhance.Brightness(bg).enhance(rng.uniform(.65,1.22))
        bg = ImageEnhance.Color(bg).enhance(rng.uniform(.55,1.35))
        images.append(resized(bg))
        labels.append(label)
    return torch.from_numpy(np.stack(images)).permute(0,3,1,2),torch.tensor(labels)


def deployed_features(model, images, paths, locator):
    """Las cajas se estiman en la foto completa y se aplican a los píxeles originales."""
    full = features(model,images)
    boxes=(full[:,0]@locator['weight'].T+locator['bias']).clamp(.01,1)
    crops=[]
    for path,box in zip(paths,boxes.tolist()):
        with Image.open(path) as raw:
            im=ImageOps.exif_transpose(raw).convert('RGB')
            crops.append(resized(im.crop(rect(box,*im.size))))
    cropped=features(model,torch.from_numpy(np.stack(crops)).permute(0,3,1,2))
    return full,cropped


def main():
    torch.manual_seed(93)
    torch.set_num_threads(4)
    original,_=read_images()
    scenes=torch.load(CACHE,weights_only=True)['parts']
    model=ObjectCNN().eval()
    model.load_state_dict(torch.load(BASE,weights_only=True)['state_dict'])
    locator=torch.load(LOCATOR,weights_only=True)
    mix=locator['mix']
    objects=load_cutouts()
    head=CorrectionHead(copy.deepcopy(model.head[-1]))
    original_paths={s:[] for s in original}
    for r in manifest_rows():
        p=Path(r['original'])
        path=next((q for q in (ROOT/p,ROOT/'data/archive/data'/p.parent.name/p.name) if q.is_file()),None)
        if path: original_paths[r['split']].append(path)
    def groups(split):
        x,_,y=original[split]
        sx,sy,kinds,names=scenes[split]
        ids=[i for i,k in enumerate(kinds) if k=='completa']
        result={}
        for name,imgs,labels,paths in [
            ('original',x,y,original_paths[split]),
            ('escenas',sx[ids],sy[ids],[FOLDER/names[i] for i in ids])]:
            a,b=deployed_features(model,imgs,paths,locator)
            result[name]=(a,b,labels)
        return result
    def predictions(net,group):
        a,b,_=group
        return net(a).softmax(-1).mean(1)*(1-mix) + net(b).softmax(-1).mean(1)*mix
    @torch.no_grad()
    def evaluate(net,groups):
        return {name:int((predictions(net,g).argmax(1)==g[-1]).sum()) for name,g in groups.items()}
    x,_,y=original['train']
    sx,sy,_,_=scenes['train']
    synthetic,cy=compose(objects,sx,2400,93)
    train=[(features(model,ims),truth) for ims,truth in ((x,y),(sx,sy),(synthetic,cy))]
    val=groups('val')
    synth_val,cv=compose(objects,scenes['val'][0],420,119)
    cf=features(model,synth_val)
    baseline=evaluate(head.base,val)
    best=None
    best_score=-float('inf')
    opt=torch.optim.AdamW(head.residual.parameters(),lr=.00065,weight_decay=.03)
    for epoch in range(1,19):
        for _ in range(45):
            batches=[]; targets=[]
            for (f,t),n in zip(train,(56,28,24)):
                idx=torch.randint(len(t),(n,))
                batches.append(f[idx,torch.randint(2,(n,))])
                targets.append(t[idx])
            inputs=torch.cat(batches)
            logits=head(inputs)
            ref=head.base(inputs[:84]).detach()
            loss=F.cross_entropy(logits,torch.cat(targets),label_smoothing=.035)
            loss+=1.8*F.kl_div((logits[:84]/2).log_softmax(1),(ref/2).softmax(1),reduction='batchmean')
            opt.zero_grad();loss.backward();opt.step()
        m=evaluate(head,val)
        with torch.no_grad():
            fit=float((head(cf).softmax(-1).mean(1).argmax(1)==cv).float().mean())
        score=fit + 2*m['original']/len(val['original'][-1]) + m['escenas']/len(val['escenas'][-1])
        if m['original']>=baseline['original']-15 and m['escenas']>=baseline['escenas']-4 and score>best_score:
            best_score=score
            best=(epoch,copy.deepcopy(head.residual.state_dict()),fit)
        print(epoch,m,round(fit,3),flush=True)
    if not best:
        raise RuntimeError('Ningún ajuste conservó la exactitud mínima de validación.')
    epoch,state,fit=best
    head.residual.load_state_dict(state)
    with torch.no_grad():
        thresholds=calibrate(torch.cat([predictions(head,g) for g in val.values()]),
                             torch.cat([g[-1] for g in val.values()])).clamp(min=.5)
    test=groups('test')
    report=dict(seed=93,cutouts=len(objects),synthetic_train=2400,epoch=epoch,
                synthetic_val_same_objects=fit,validation_before=baseline,validation_after=evaluate(head,val),
                test_counts={k:len(v[-1]) for k,v in test.items()},test_before=evaluate(head.base,test),
                test_after=evaluate(head,test))
    artifact=dict(state=state,thresholds=thresholds.tolist(),base_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest(),
                  locator_sha256=hashlib.sha256(LOCATOR.read_bytes()).hexdigest())
    tmp=CHECKPOINT.with_suffix('.tmp')
    torch.save(artifact,tmp)
    tmp.replace(CHECKPOINT)
    save_json(ROOT/'results/correcciones.json',report)
    print(report,flush=True)


if __name__=='__main__':
    main()
