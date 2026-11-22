"""Controlled BIT fine-tuning and reference-convention audit for LEVIR-CD.

All geometric translations are integer, zero-filled, and evaluated on one common
valid support. Test scores never select checkpoints or hyperparameters.
"""
import argparse
import contextlib
import hashlib
import json
import os
import pathlib
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Evaluation device. Default 'cuda' (registered setting). NNDL_DEVICE=mps|cpu lets the evaluation run on a Mac (exploratory re-runs only).
DEVICE = os.environ.get('NNDL_DEVICE', 'cuda')
# MPS has no int64 index_add_: the per-image count accumulators live on the CPU there.
COUNT_DEVICE = 'cpu' if DEVICE == 'mps' else DEVICE
LOADER_WORKERS = int(os.environ.get('NNDL_LOADER_WORKERS', '4'))
sys.path.insert(0, str(ROOT/'upstream/BIT_CD'))
import models
_resnet18 = models.resnet18
def _offline_resnet(*args, **kwargs):
    kwargs['pretrained'] = False  # a full, verified official checkpoint is loaded below
    return _resnet18(*args, **kwargs)
models.resnet18 = _offline_resnet
from models.networks import BASE_Transformer

def write_json(path, value):
    path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_num_threads(4)

def shift(x, dx, dy):
    """Positive dx/dy moves content right/down; no circular wraparound."""
    out=torch.zeros_like(x);h,w=x.shape[-2:]
    if abs(dx)>=w or abs(dy)>=h:return out
    out[...,max(dy,0):min(h,h+dy),max(dx,0):min(w,w+dx)] = \
        x[...,max(-dy,0):min(h,h-dy),max(-dx,0):min(w,w-dx)]
    return out

def to_device(x, non_blocking=False):
    return x.cuda(non_blocking=non_blocking) if DEVICE == 'cuda' else x.to(DEVICE)

def load_model(checkpoint):
    model=BASE_Transformer(input_nc=3,output_nc=2,token_len=4,resnet_stages_num=4,
        with_pos='learned',enc_depth=1,dec_depth=8,decoder_dim_head=8)
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False)
    state=ckpt.get('model_G_state_dict',ckpt.get('model',ckpt.get('state_dict',ckpt)))
    model.load_state_dict(state,strict=True)
    return model.cuda() if DEVICE == 'cuda' else model.to(DEVICE)

class Tiles(Dataset):
    def __init__(self, data_root, split, training=False, seed=2026):
        self.split=split;self.training=training;self.seed=seed;self.epoch=0
        path=pathlib.Path(data_root)/split
        self.names=sorted(p.name for p in (path/'A').glob('*.png'))
        assert len(self.names)=={'train':445,'val':64,'test':128}[split]
        self.array=np.empty((len(self.names),1024,1024,7),dtype=np.uint8)
        for i,name in enumerate(self.names):
            self.array[i,:,:,:3]=np.asarray(Image.open(path/'A'/name).convert('RGB'))
            self.array[i,:,:,3:6]=np.asarray(Image.open(path/'B'/name).convert('RGB'))
            self.array[i,:,:,6]=np.asarray(Image.open(path/'label'/name).convert('L'))//255
        print(f'LOADED {split} {len(self.names)} originals, {len(self)} tiles, {self.array.nbytes} bytes',flush=True)
    def __len__(self):return len(self.names)*16
    def __getitem__(self,index):
        image,tile=divmod(index,16);row,col=divmod(tile,4)
        item=self.array[image,row*256:(row+1)*256,col*256:(col+1)*256]
        if self.training:
            rng=random.Random(self.seed+self.epoch*100000+index)
            if rng.random()<.5:item=item[:,::-1]
            if rng.random()<.5:item=item[::-1]
            item=np.rot90(item,rng.randrange(4))
        x=torch.from_numpy(np.ascontiguousarray(item[:,:,:6].transpose(2,0,1)))
        y=torch.from_numpy(np.ascontiguousarray(item[:,:,6]))
        return x,y,image,index

def loader(dataset,batch=32,training=False,seed=2026):
    g=torch.Generator().manual_seed(seed)
    return DataLoader(dataset,batch_size=batch,shuffle=training,num_workers=LOADER_WORKERS,
        pin_memory=(DEVICE == 'cuda'),generator=g,persistent_workers=False,drop_last=False)

def unpack(x,y):
    x=x.cuda(non_blocking=True).float().div_(127.5).sub_(1)
    return x[:,:3],x[:,3:6],y.cuda(non_blocking=True).long()

def counts(pred,y,margin=16):
    region=slice(margin,-margin if margin else None)
    pred=pred[:,region,region]
    y=y[:,region,region]
    code=(y*2+pred).reshape(y.shape[0],-1)
    return torch.stack([(code==i).sum(1) for i in range(4)],dim=1)

def metrics(c):
    tn,fp,fn,tp=[float(x) for x in np.asarray(c).sum(axis=0)]
    return {'f1':2*tp/max(2*tp+fp+fn,1),'iou':tp/max(tp+fp+fn,1),
            'precision':tp/max(tp+fp,1),'recall':tp/max(tp+fn,1),
            'tp':int(tp),'fp':int(fp),'fn':int(fn),'tn':int(tn)}

def add_counts(total,image,c):
    total.index_add_(0,image.to(total.device),c.to(total.device))

@torch.inference_mode()
def clean_validation(model,dataset,batch):
    model.eval();total=torch.zeros((len(dataset.names),4),device='cuda',dtype=torch.int64)
    for x,y,image,index in loader(dataset,batch):
        a,b,y=unpack(x,y)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=model(a,b).argmax(1)
        add_counts(total,image,counts(p,y))
    return metrics(total.cpu().numpy())

def save_checkpoint(path,model,optimizer,scheduler,epoch,best,args):
    value={'model':model.state_dict(),'optimizer':optimizer.state_dict(),
        'scheduler':scheduler.state_dict(),'epoch':epoch,'best_clean_val_f1':best,
        'args':vars(args),'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),
        'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all()}
    temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)

def train(args,train_set=None,val_set=None):
    seed_all(args.seed);out=ROOT/'runs'/args.name;out.mkdir(parents=True,exist_ok=True)
    model=load_model(args.initial)
    opt=torch.optim.SGD(model.parameters(),lr=args.lr,momentum=.9,weight_decay=.0005)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda ep:max(0.,1-ep/args.epochs))
    train_set=train_set or Tiles(args.data,'train',True,args.seed)
    val_set=val_set or Tiles(args.data,'val')
    start=0;best=-1.;history=[]
    if (out/'last.pt').exists():
        c=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        contract=('mode','epochs','batch','lr','seed','initial')
        assert all(c['args'][k]==getattr(args,k) for k in contract),'Resume configuration mismatch'
        model.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);scheduler.load_state_dict(c['scheduler'])
        start=c['epoch']+1;best=c['best_clean_val_f1']
        random.setstate(c['rng_python']);np.random.set_state(c['rng_numpy']);torch.set_rng_state(c['rng_torch'])
        torch.cuda.set_rng_state_all(c['rng_cuda'])
        history=json.loads((out/'history.json').read_text())
    write_json(out/'config.json',vars(args))
    directions=[(8,0),(-8,0),(0,8),(0,-8)]
    for epoch in range(start,args.epochs):
        tic=time.time();model.train();train_set.epoch=epoch
        loss_sum=0.;n=0;torch.cuda.reset_peak_memory_stats()
        for step,(x,y,image,index) in enumerate(loader(train_set,args.batch,True,args.seed+epoch)):
            a,b,y=unpack(x,y)
            if args.mode=='fixed':a=shift(a,8,0)
            elif args.mode=='random':
                # Per-sample direction, independent of the common spatial transforms.
                d=torch.tensor([random.Random(args.seed+epoch*100000+int(i)+9000000).randrange(4)
                                for i in index],device='cuda')
                augmented=torch.empty_like(a)
                for j,(dx,dy) in enumerate(directions):
                    sel=d==j
                    if sel.any():augmented[sel]=shift(a[sel],dx,dy)
                a=augmented
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(a,b)
                loss=F.cross_entropy(logits[:,:,16:-16,16:-16],y[:,16:-16,16:-16])
            loss.backward();opt.step();loss_sum+=loss.item()*len(x);n+=len(x)
            if step%100==0:
                print(json.dumps({'event':'train_step','name':args.name,'epoch':epoch+1,
                    'step':step,'loss':loss.item(),'elapsed_s':round(time.time()-tic,1)}),flush=True)
        val=clean_validation(model,val_set,args.batch);scheduler.step()
        row={'epoch':epoch+1,'loss':loss_sum/n,'val':val,'seconds':time.time()-tic,
             'peak_gpu_gib':torch.cuda.max_memory_allocated()/2**30}
        history.append(row)
        improved=val['f1']>best
        if improved:best=val['f1']
        save_checkpoint(out/'last.pt',model,opt,scheduler,epoch,best,args)
        if improved:
            # Keep only model + provenance in best.pt; optimizer is retained in last.pt.
            temp=out/'best.tmp';torch.save({'model':model.state_dict(),'epoch':epoch,
                'best_clean_val_f1':best,'args':vars(args)},temp);temp.replace(out/'best.pt')
        write_json(out/'history.json',history)
        write_json(out/'progress.json',{'status':'training','name':args.name,**row,'best_f1':best})
        print(json.dumps({'event':'epoch_complete','name':args.name,**row}),flush=True)
    write_json(out/'progress.json',{'status':'training_complete','name':args.name,'epochs':args.epochs,'best_f1':best})
    del model,opt;torch.cuda.empty_cache()

@torch.inference_mode()
def evaluate(args):
    seed_all(args.seed);out=ROOT/'results'/args.name;out.mkdir(parents=True,exist_ok=True)
    model=load_model(args.checkpoint);model.eval();dataset=Tiles(args.data,args.split)
    all_rows=[];all_counts={};tic=time.time();full_clean_metrics=None
    conditions=[(0,'none',0,0)]
    for magnitude in args.magnitudes:
        for direction,(dx,dy) in {'right':(magnitude,0),'left':(-magnitude,0),
                                 'down':(0,magnitude),'up':(0,-magnitude)}.items():
            conditions.append((magnitude,direction,dx,dy))
    for magnitude,direction,dx,dy in conditions:
        protocols=['clean'] if magnitude==0 else ['P1','P2','P3']
        totals={p:torch.zeros((len(dataset.names),4),device='cuda',dtype=torch.int64) for p in protocols}
        full_clean=torch.zeros((len(dataset.names),4),device='cuda',dtype=torch.int64) if magnitude==0 else None
        for x,y,image,index in loader(dataset,args.batch):
            a,b,y=unpack(x,y)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if magnitude==0:
                    p=model(a,b).argmax(1);add_counts(totals['clean'],image,counts(p,y))
                    add_counts(full_clean,image,counts(p,y,margin=0))
                else:
                    pb=model(a,shift(b,dx,dy)).argmax(1)
                    pa=model(shift(a,dx,dy),b).argmax(1)
                    add_counts(totals['P1'],image,counts(pb,y))
                    add_counts(totals['P2'],image,counts(pa,y))
                    add_counts(totals['P3'],image,counts(pb,shift(y,dx,dy)))
        if full_clean is not None:
            full_clean_metrics=metrics(full_clean.cpu().numpy())
        for protocol,total in totals.items():
            c=total.cpu().numpy();key=f'{protocol}_{magnitude}_{direction}';all_counts[key]=c
            row={'key':key,'protocol':protocol,'magnitude':magnitude,'direction':direction,**metrics(c)}
            all_rows.append(row);print(json.dumps({'event':'evaluation',**row}),flush=True)
        write_json(out/'partial.json',{'status':'evaluating','rows':all_rows,'seconds':time.time()-tic})
    rng=np.random.default_rng(2026);draws=rng.integers(0,len(dataset.names),(2000,len(dataset.names)))
    def bootstrap_f1(c):
        t=c[draws].sum(1);return 2*t[:,3]/np.maximum(2*t[:,3]+t[:,1]+t[:,2],1)
    clean=all_counts['clean_0_none'];bc=bootstrap_f1(clean)
    for row in all_rows:
        boot=bootstrap_f1(all_counts[row['key']])
        row['f1_ci95']=np.quantile(boot,[.025,.975]).tolist()
        row['delta_from_clean_pp']=100*(row['f1']-metrics(clean)['f1'])
        row['delta_ci95_pp']=(100*np.quantile(boot-bc,[.025,.975])).tolist()
    p2=[r for r in all_rows if r['protocol']=='P2']
    summary={'status':'complete','name':args.name,'split':args.split,'checkpoint':args.checkpoint,
        'checkpoint_sha256':hashlib.sha256(pathlib.Path(args.checkpoint).read_bytes()).hexdigest(),
        'margin':16,'tile_size':256,'original_images':len(dataset.names),'tiles':len(dataset),
        'valid_pixels':len(dataset)*224*224,'precision':'bfloat16 inference; metrics int64',
        'seconds':time.time()-tic,'rows':all_rows,
        'clean_full_tile_metrics':full_clean_metrics,
        'mean_P2_f1':float(np.mean([r['f1'] for r in p2])) if p2 else None,
        'worst_P2_f1':min([r['f1'] for r in p2],default=None)}
    np.savez_compressed(out/'per_image_counts.npz',**all_counts)
    write_json(out/'metrics.json',summary)
    make_examples(model,dataset,out)
    print(json.dumps({'event':'evaluation_complete','name':args.name,'seconds':summary['seconds']}),flush=True)

@torch.inference_mode()
def make_examples(model,dataset,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Fixed selection rule: first three lexicographic tiles with >1% changed pixels.
    selected=[]
    for i in range(len(dataset)):
        x,y,image,index=dataset[i]
        if y.float().mean()>.01:selected.append(i)
        if len(selected)==3:break
    for index in selected:
        x,y,image,index=dataset[index];a,b,y=unpack(x[None],y[None]);bs=shift(b,8,0)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=model(a,bs).argmax(1)
        label=y[0].cpu().numpy();moved=shift(y,8,0)[0].cpu().numpy();pred=p[0].cpu().numpy()
        fig,ax=plt.subplots(2,3,figsize=(10,7))
        ax[0,0].imshow(x[:3].permute(1,2,0));ax[0,0].set_title('A (unchanged input)')
        ax[0,1].imshow(((bs[0].permute(1,2,0).float().cpu()+1)*127.5).byte());ax[0,1].set_title('B shifted right by 8 px')
        ax[0,2].imshow(pred,cmap='gray');ax[0,2].set_title('Same prediction')
        ax[1,0].imshow(label,cmap='gray');ax[1,0].set_title('P1: original label')
        ax[1,1].imshow(moved,cmap='gray');ax[1,1].set_title('P3: shifted label')
        rgb=np.zeros((*label.shape,3),np.uint8);rgb[(pred==1)&(label==1)]=[0,180,0]
        rgb[(pred==1)&(label==0)]=[220,0,0];rgb[(pred==0)&(label==1)]=[0,100,255]
        ax[1,2].imshow(rgb);ax[1,2].set_title('P1: TP green, FP red, FN blue')
        for axy in ax.flat:axy.axis('off')
        fig.suptitle(f'{dataset.names[image]} / tile {index%16}; illustrative, not model selection')
        fig.tight_layout();fig.savefig(out/f'example_{index:04d}.png',dpi=150);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['evaluate','train','batch'])
    p.add_argument('--data',default=str(ROOT/'data/LEVIR-CD'));p.add_argument('--name',default='official')
    p.add_argument('--checkpoint',default=str(ROOT/'upstream/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt'))
    p.add_argument('--initial',default=str(ROOT/'upstream/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt'))
    p.add_argument('--mode',choices=['clean','fixed','random'],default='clean')
    p.add_argument('--epochs',type=int,default=30);p.add_argument('--batch',type=int,default=32)
    p.add_argument('--lr',type=float,default=.0005);p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--split',choices=['val','test'],default='test');p.add_argument('--magnitudes',type=int,nargs='*',default=[4,8,16])
    args=p.parse_args()
    if args.action=='evaluate':evaluate(args)
    elif args.action=='train':train(args)
    else:
        initial=args.initial
        train_set=Tiles(args.data,'train',True,args.seed);val_set=Tiles(args.data,'val')
        for mode in ['clean','fixed','random']:
            args.mode=mode;args.name=f'ft_{mode}_s{args.seed}';args.initial=initial
            train(args,train_set,val_set)
        del train_set,val_set
        for mode in ['clean','fixed','random']:
            args.name=f'ft_{mode}_s{args.seed}';args.checkpoint=str(ROOT/'runs'/args.name/'best.pt')
            args.split='test';evaluate(args)
        write_json(ROOT/'results/batch_complete.json',{'status':'complete','time':time.time()})

if __name__=='__main__':main()
