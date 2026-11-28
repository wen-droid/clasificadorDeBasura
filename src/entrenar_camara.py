"""Ajuste para fotografías de cámara con ejemplos de calzado, ropa y envoltorios."""
import copy
import gzip
import hashlib
import json
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from common import CLASSES, ROOT, save_json
from materiales import read_images, augment
from objetos import ObjectCNN, calibrate, measure, predict
from fondos import CHECKPOINT as BASE
from preparar_fondos import CACHE, INDEX

CHECKPOINT = ROOT/'models/camara.pt'


def fashion():
    folder = ROOT/'data/fashion'
    image_bytes = (folder/'train-images-idx3-ubyte.gz').read_bytes()
    label_bytes = (folder/'train-labels-idx1-ubyte.gz').read_bytes()
    if (hashlib.md5(image_bytes).hexdigest() != '8d4fb7e6c68d591d4c3dfef9ec88bf0d' or
            hashlib.md5(label_bytes).hexdigest() != '25c81989df183df01b3e8a0aad5dffbe'):
        raise ValueError('Se requieren los archivos oficiales de entrenamiento de Fashion-MNIST.')
    imgs = torch.from_numpy(np.frombuffer(gzip.decompress(image_bytes),np.uint8,offset=16).copy()).view(-1,1,28,28)
    labels = torch.from_numpy(np.frombuffer(gzip.decompress(label_bytes),np.uint8,offset=8).copy())
    keep = labels!=8  # El bolso no pertenece a ninguna de las dos categorías.
    return imgs[keep], torch.where(torch.isin(labels[keep],torch.tensor([5,7,9])),8,3)


def composites(imgs, backgrounds):
    n = len(imgs)
    source = imgs.float()/255
    # Varía la escala y posición del producto, conservando la silueta.
    scale = torch.empty(n).uniform_(1.05,1.65)
    zeros = torch.zeros(n)
    affine = torch.stack([scale,zeros,torch.empty(n).uniform_(-.3,.3),
                          zeros,scale,torch.empty(n).uniform_(-.3,.3)],1).reshape(-1,2,3)
    grid = F.affine_grid(affine,(n,1,96,96),align_corners=False)
    gray = F.grid_sample(source,grid,align_corners=False)
    mask = (gray*12).clamp(0,1)
    tint = torch.rand(n,3,1,1)*.65+.35
    foreground = (gray*.85+.12)*tint
    # Una zona parcial ofrece textura de fondo sin un segundo objeto completo.
    bg = F.interpolate(backgrounds[:,:,8:40,12:44].float()/255,(96,96),mode='bilinear',align_corners=False)
    return foreground*mask + bg*(1-mask)


def main():
    torch.manual_seed(76)
    torch.set_num_threads(4)
    product, product_labels = fashion()
    data,_ = read_images()
    scenes = torch.load(CACHE,weights_only=True)['parts']
    index = json.loads(INDEX.read_bytes())
    cats = defaultdict(set)
    for ann in index['annotations']:
        cats[ann['image_id']].add(ann['category_id'])
    wrappers = {i['file_name'] for i in index['images'] if cats[i['id']]=={39}}
    scene_x,scene_y,kinds,names = scenes['train']
    pools = {kind:torch.tensor([i for i,k in enumerate(kinds) if k==kind]) for kind in ('completa','recorte')}
    wrap = torch.tensor([i for i,name in enumerate(names) if name in wrappers and scene_y[i]==7])
    train,_,truth = data['train']
    teacher = ObjectCNN().to(memory_format=torch.channels_last).eval()
    teacher.load_state_dict(torch.load(BASE,weights_only=True)['state_dict'])
    model = copy.deepcopy(teacher)
    def evaluate(split):
        x,_,y = data[split]
        scene,sy,sk,_ = scenes[split]
        groups = {'original':(x,y)}
        for k in pools:
            ids=[i for i,v in enumerate(sk) if v==k]
            groups[k]=(scene[ids],sy[ids])
        return {k:measure(predict(x,model.probabilities),y) for k,(x,y) in groups.items()}
    def score(m):
        return (.40*m['original']['macro_f1'] + .30*m['completa']['accuracy']
                + .30*m['recorte']['accuracy'])
    baseline=evaluate('val')
    best, epoch_best = score(baseline),0
    best_state=copy.deepcopy(model.state_dict())
    opt=torch.optim.AdamW(model.parameters(),lr=.00022,weight_decay=.005)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,12,eta_min=.000025)
    sample_weights = torch.where(product_labels==8,2.,1.)
    history=[]
    for epoch in range(1,13):
        model.train()
        for batch in torch.randperm(len(train))[:48*48].split(48):
            ids=torch.multinomial(sample_weights,16,replacement=True)
            views=[pool[torch.randint(len(pool),(n,))] for pool,n in
                   [(pools['completa'],14),(pools['recorte'],14),(wrap,4)]]
            j=torch.cat(views)
            real=augment(train[batch].float()/255)
            syn=composites(product[ids],scene_x[torch.randint(len(scene_x),(16,))])
            sx=scene_x[j].float()/255
            # Los productos y envoltorios pueden sostenerse en distintas orientaciones.
            for part in (syn,sx):
                n=len(part)//2
                part[:n]=torch.rot90(part[:n],int(torch.randint(1,4,()).item()),(-2,-1))
            x=torch.cat([real,augment(syn),augment(sx)]).contiguous(memory_format=torch.channels_last)
            y=torch.cat([truth[batch],product_labels[ids],scene_y[j]])
            logits=model(x)
            with torch.no_grad():
                soft=(teacher(real)/2).softmax(1)
            loss=F.cross_entropy(logits,y,label_smoothing=.025)+1.6*F.kl_div(
                (logits[:len(batch)]/2).log_softmax(1),soft,reduction='batchmean')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        schedule.step()
        model.eval()
        m=evaluate('val')
        history.append([epoch, score(m), m['original']['macro_f1'], m['completa']['accuracy'],m['recorte']['accuracy']])
        print(history[-1],flush=True)
        if score(m)>best and m['original']['macro_f1']>=baseline['original']['macro_f1']-.018:
            best,epoch_best,best_state=score(m),epoch,copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    x,_,y=data['val']
    sx,sy,kinds,_=scenes['val']
    ids=[i for i,k in enumerate(kinds) if k=='completa']
    thresholds=calibrate(torch.cat([predict(x,model.probabilities),predict(sx[ids],model.probabilities)]),
                         torch.cat([y,sy[ids]])).clamp(min=.5)
    torch.save(dict(state_dict=best_state,classes=CLASSES,epoch=epoch_best,thresholds=thresholds.tolist()),CHECKPOINT)
    save_json(ROOT/'results/camara.json',dict(selected_epoch=epoch_best,history=history,
              wrapper_train_views=len(wrap),fashion_examples=len(product),baseline_validation=baseline,
              test=evaluate('test')))
    print('Seleccionada',epoch_best,flush=True)


if __name__=='__main__':
    main()
