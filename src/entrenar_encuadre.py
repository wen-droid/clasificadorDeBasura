"""Ajusta la última capa para encuadres, con la CNN congelada y selección por validación."""
import hashlib

import torch
from torch.nn import functional as F

from common import ROOT, CLASSES, save_json
from fondos import CHECKPOINT as BASE
from materiales import read_images, augment
from objetos import ObjectCNN, calibrate
from preparar_fondos import CACHE

OUT = ROOT/'models/encuadre.pt'


@torch.no_grad()
def features(model, x, zoom=False):
    batches = []
    for batch in x.split(96):
        batch = batch.float()/255
        if zoom:
            batch = augment(F.interpolate(batch[:,:,14:-14,14:-14], (96,96), mode='bilinear', align_corners=False))
        paired = torch.cat([batch, batch.flip([-1])])
        for block in model.blocks:
            paired = F.max_pool2d(block(paired), 2)
        batches.append(torch.stack(paired.flatten(1).chunk(2), dim=1))
    return torch.cat(batches)


def scores(head, x):
    return head(x).softmax(-1).mean(1)


def metrics(head, groups):
    result = {}
    for key,(x,y) in groups.items():
        pred = scores(head,x).argmax(1)
        correct = pred == y
        recall = [float(correct[y==i].float().mean()) for i in y.unique()]
        result[key] = dict(n=len(y), correct=int(correct.sum()), mean_recall=sum(recall)/len(recall))
    return result


def main():
    torch.manual_seed(64)
    torch.set_num_threads(4)
    model = ObjectCNN().eval()
    base = torch.load(BASE,weights_only=True)
    model.load_state_dict(base['state_dict'])
    scenes = torch.load(CACHE,weights_only=True)['parts']
    originals,_ = read_images()
    def groups(split):
        imgs,_,labels = originals[split]
        x,y,kinds,_ = scenes[split]
        idx = [i for i,k in enumerate(kinds) if k=='recorte']
        return dict(original=(features(model,imgs),labels), cercano=(features(model,imgs,True),labels),
                    taco=(features(model,x[idx]),y[idx]))
    train, val = groups('train'), groups('val')
    w0 = model.head[-1].weight.detach().clone()
    head = model.head[-1]
    initial = metrics(head,val)
    def criterion(m):
        return sum(v['mean_recall'] for v in m.values())/len(m)
    best = criterion(initial)
    state = {k:v.detach().clone() for k,v in head.state_dict().items()}
    opt = torch.optim.AdamW(head.parameters(), lr=.00035)
    epoch_best = 0
    for epoch in range(1,13):
        for _ in range(48):
            inputs, targets = [], []
            for x,y in train.values():
                idx = torch.multinomial(y.bincount(minlength=10).clamp_min(1)[y].float().pow(-.65),32,replacement=True)
                inputs.append(x[idx,torch.randint(2,(32,))]); targets.append(y[idx])
            loss = F.cross_entropy(head(torch.cat(inputs)),torch.cat(targets),label_smoothing=.03)
            loss += (head.weight-w0).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        m = metrics(head,val)
        if criterion(m)>best:
            best,epoch_best=criterion(m),epoch
            state={k:v.detach().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(state)
    with torch.no_grad():
        thresholds=calibrate(torch.cat([scores(head,x) for x,y in val.values()]), torch.cat([y for x,y in val.values()])).clamp(min=.5)
        test=groups('test')
        after=metrics(head,test)
        head.load_state_dict({k:base['state_dict']['head.2.'+k] for k in state})
        before=metrics(head,test)
    digest=hashlib.sha256(BASE.read_bytes()).hexdigest()
    tmp=OUT.with_suffix('.tmp')
    torch.save(dict(head=state,thresholds=thresholds.tolist(),base_sha256=digest,classes=CLASSES),tmp)
    tmp.replace(OUT)
    save_json(ROOT/'results/encuadre.json',dict(epoch=epoch_best,base_sha256=digest,test_before=before,test_after=after))
    print(epoch_best,before,after,flush=True)


if __name__=='__main__':
    main()
