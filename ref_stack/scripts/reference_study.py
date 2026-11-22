"""Reference-conditioned task v2. Separate outputs and code from the v1 study."""
import argparse
import hashlib
import json
import math
import pathlib
import random
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
import study
from reference_geometry import sample,phase_estimate,self_check
from reference_ecc import ecc_estimate_frame,ECC_METHODS

ROOT=pathlib.Path(__file__).resolve().parents[1]
V1=study.ROOT
DEFAULT_INITIAL=str(V1/'upstream/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt')

def source_hash():
    return hashlib.sha256(pathlib.Path(__file__).read_bytes()+
        pathlib.Path(__file__).with_name('reference_geometry.py').read_bytes()+
        pathlib.Path(study.__file__).read_bytes()+
        pathlib.Path(__file__).with_name('reference_ecc.py').read_bytes()+
        (ROOT/'configs/reference_task_v2.json').read_bytes()).hexdigest()

class Frames:
    def __init__(self,path,limit=0):
        path=pathlib.Path(path);self.names=sorted(p.name for p in (path/'A').glob('*.png'))
        if limit:self.names=self.names[:limit]
        assert self.names,'No image pairs found'
        self.array=np.empty((len(self.names),1024,1024,7),np.uint8)
        for i,name in enumerate(self.names):
            for c,sl in [('A',slice(0,3)),('B',slice(3,6))]:
                im=Image.open(path/c/name).convert('RGB');assert im.size==(1024,1024)
                self.array[i,:,:,sl]=np.asarray(im)
            im=Image.open(path/'label'/name).convert('L');assert im.size==(1024,1024)
            self.array[i,:,:,6]=np.asarray(im)//255
        print('FRAMES_READY',str(path),len(self.names),self.array.nbytes,flush=True)

def condition(reference='B',u=(0,0),v=(0,0)):
    return {'reference':reference,'u':list(u),'v':list(v),
            'key':f'{reference}_u{u[0]}_{u[1]}_v{v[0]}_{v[1]}'}

def panel(kind):
    if kind=='validation':
        return [condition(r,v=v) for r in ['A','B'] for v in [(0,0),(4,0),(0,4),(8,0),(0,8)]]
    if kind=='pilot':
        return [condition(r,v=v) for r in ['A','B'] for v in [(0,0),(8,0),(16,0)]]+\
               [condition(r,u=(8,-8),v=(8,0)) for r in ['A','B']]
    if kind=='external':
        return [condition(r,v=v) for r in ['A','B'] for v in [(0,0),(8,0),(6,6),(16,0)]]
    vectors=[(0,0),(4,0),(-4,0),(0,4),(0,-4),(8,0),(-8,0),(0,8),(0,-8),
             (6,6),(-6,6),(6,-6),(-6,-6),(12,0),(-12,0),(0,12),(0,-12),
             (16,0),(-16,0),(0,16),(0,-16),(24,0),(-24,0),(0,24),(0,-24)]
    return [condition(r,v=v) for r in ['A','B'] for v in vectors]+\
           [condition(r,u=(8,-8),v=v) for r in ['A','B'] for v in [(0,0),(8,0),(16,0),(24,0)]]

class ReferenceTiles(Dataset):
    def __init__(self,frames,training=False,mode='canonical_clean',seed=2027):
        self.frames=frames;self.names=frames.names;self.training=training;self.mode=mode
        self.seed=seed;self.epoch=0;self.current=condition();self.method='none';self.corrections=[]
    def __len__(self):return len(self.names)*16
    def set_condition(self,c,method='none'):
        self.current=c;self.method=method;self.corrections=[]
        if method.endswith('phase'):
            for frame in self.frames.array:
                self.corrections.append(phase_estimate(frame[:,:,:3],frame[:,:,3:6],c['reference'],c['u'],c['v']))
        elif method in ECC_METHODS:
            zero_cache=getattr(self,'zero_estimates',None)
            if zero_cache is None:zero_cache=self.zero_estimates={}
            for i,frame in enumerate(self.frames.array):
                self.corrections.append(ecc_estimate_frame(frame,c,method.endswith('_rel'),zero_cache,(i,c['reference'],tuple(c['u']))))
    def __getitem__(self,index):
        image,tile=divmod(index,16);row,col=divmod(tile,4);frame=self.frames.array[image]
        correction=(0,0)
        if self.training:
            rng=random.Random(self.seed+self.epoch*100000+index)
            if rng.random()<.5:frame=frame[:,::-1]
            if rng.random()<.5:frame=frame[::-1]
            frame=np.rot90(frame,rng.randrange(4))
            vrng=random.Random(self.seed+self.epoch*100000+index+9000000)
            vectors=[(m,0) for m in (4,-4,8,-8)]+[(0,m) for m in (4,-4,8,-8)]
            v=vectors[vrng.randrange(len(vectors))]
            r='B';u=(0,0)
            if self.mode=='canonical_clean':v=(0,0)
            # Independent streams keep each factorial factor matched across arms.
            rrng=random.Random(self.seed+self.epoch*100000+index+18000000)
            urng=random.Random(self.seed+self.epoch*100000+index+27000000)
            if self.mode in ('reference_only','reference_balanced'):r=['A','B'][rrng.randrange(2)]
            if self.mode in ('origin_only','reference_balanced'):u=(urng.choice([-8,0,8]),urng.choice([-8,0,8]))
        else:
            r=self.current['reference'];u=self.current['u'];v=self.current['v']
            if self.method.endswith('oracle'):correction=v
            elif self.method.endswith('phase') or self.method in ECC_METHODS:correction=self.corrections[image]['correction']
        a,b,y,mask=sample(frame[:,:,:3],frame[:,:,3:6],frame[:,:,6],row*256,col*256,r,u,v,correction)
        x=np.concatenate([a,b],axis=2).transpose(2,0,1)
        return (torch.from_numpy(np.ascontiguousarray(x)),torch.from_numpy(y.copy()),
                torch.from_numpy(mask.copy()),image,index)

def unpack(x,y,mask):
    x=study.to_device(x,True).float().div_(127.5).sub_(1)
    return x[:,:3],x[:,3:6],study.to_device(y,True).long(),study.to_device(mask,True)

THRESHOLDS=(0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9)
LOGIT_CUTS=tuple(math.log(t/(1-t)) for t in THRESHOLDS)  # p(change)>t  <=>  logit1-logit0 > log(t/(1-t))

def masked_counts(pred,y,mask):
    codes=y*2+pred
    return torch.stack([((codes==i)&mask).sum((1,2)) for i in range(4)],dim=1)

@torch.inference_mode()
def evaluate_panel(model,frames,conditions,batch=16,methods=('none',),bootstrap=0,out=None,threshold_counts=False):
    model.eval();dataset=ReferenceTiles(frames);rows=[];raw={};raw_thr={};start=time.time()
    for c in conditions:
        for method in methods:
            dataset.set_condition(c,method)
            total=torch.zeros((len(frames.names),4),device=study.COUNT_DEVICE,dtype=torch.int64)
            if threshold_counts:total_thr=torch.zeros((len(THRESHOLDS),len(frames.names),4),device=study.COUNT_DEVICE,dtype=torch.int64)
            for x,y,mask,image,index in study.loader(dataset,batch):
                source,ref,y,mask=unpack(x,y,mask)
                with torch.autocast(study.DEVICE,dtype=torch.bfloat16):
                    if method.startswith('chrono_') and c['reference']=='A':logits=model(ref,source)[:,:,32:288,32:288]
                    else:logits=model(source,ref)[:,:,32:288,32:288]
                assert logits.shape[-2:]==(256,256)
                study.add_counts(total,image,masked_counts(logits.argmax(1),y,mask))
                if threshold_counts:
                    diff=logits.float();diff=diff[:,1]-diff[:,0]
                    for k,cut in enumerate(LOGIT_CUTS):study.add_counts(total_thr[k],image,masked_counts((diff>cut).long(),y,mask))
            counts=total.cpu().numpy();assert np.all(counts.sum(1)==960*960)
            key=c['key']+'_'+method;raw[key]=counts
            if threshold_counts:
                raw_thr[key]=total_thr.cpu().numpy()
                assert np.array_equal(raw_thr[key][THRESHOLDS.index(0.5)],counts),'threshold 0.5 must equal argmax counts'
            row={**c,'method':method,'key':key,**study.metrics(counts)}
            if method.endswith('phase') or method in ECC_METHODS:
                corrections=np.array([e['correction'] for e in dataset.corrections])
                errors=np.linalg.norm(corrections-np.array(c['v']),axis=1)
                row['registration']={'median_synthetic_error_px':float(np.median(errors)),
                    'p90_synthetic_error_px':float(np.quantile(errors,.9)),
                    'accepted_fraction':float(np.mean([e['accepted'] for e in dataset.corrections]))}
            rows.append(row)
            print(json.dumps({'event':'v2_evaluation',**row}),flush=True)
            if out:study.write_json(out/'partial.json',{'status':'running','rows':rows})
    if bootstrap:
        draws=np.random.default_rng(2027).integers(0,len(frames.names),(bootstrap,len(frames.names)))
        for row in rows:
            s=raw[row['key']][draws].sum(1);values=2*s[:,3]/np.maximum(2*s[:,3]+s[:,1]+s[:,2],1)
            row['f1_ci95']=np.quantile(values,[.025,.975]).tolist()
    result={'status':'complete','task':'reference_conditioned_v2','original_images':len(frames.names),
        'original_names':frames.names,
        'valid_pixels_per_image':960*960,'input_size':320,'core_size':256,'halo':32,'rows':rows,
        'seconds':time.time()-start,'score':float(np.mean([r['f1'] for r in rows if r['method']=='none'])) if any(r['method']=='none' for r in rows) else None}
    if out:
        np.savez_compressed(out/'per_image_counts.npz',**raw);study.write_json(out/'metrics.json',result)
        if threshold_counts:np.savez_compressed(out/'per_image_counts_thresholds.npz',thresholds=np.array(THRESHOLDS),**raw_thr)
    return result

@torch.inference_mode()
def origin_consistency(model,frames,batch=16):
    """Compare the same geographic pixels after a common input/output shift.

    This also includes sensitivity to the fixed tiling grid and its context.
    It is a separate diagnostic, not an accuracy or exact equivariance claim.
    """
    model.eval();dataset=ReferenceTiles(frames);rows=[];raw={}
    u=(8,-8);ux,uy=u
    x0=max(32,32-ux);x1=min(992,992-ux)
    y0=max(32,32-uy);y1=min(992,992-uy)
    support=(x1-x0)*(y1-y0)
    for reference in ['A','B']:
        for v in [(0,0),(8,0)]:
            per_image=[]
            for image in range(len(frames.names)):
                grids=[]
                for origin in [(0,0),u]:
                    dataset.set_condition(condition(reference,origin,v))
                    grid=np.empty((1024,1024),np.float32)
                    for start in range(0,16,batch):
                        samples=[dataset[image*16+k] for k in range(start,min(start+batch,16))]
                        x=torch.stack([s[0] for s in samples]).cuda().float().div_(127.5).sub_(1)
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            logits=model(x[:,:3],x[:,3:6])[:,:,32:288,32:288]
                        probs=logits.float().softmax(1)[:,1].cpu().numpy()
                        for k,prob in enumerate(probs,start):
                            row,col=divmod(k,4);grid[row*256:(row+1)*256,col*256:(col+1)*256]=prob
                    grids.append(grid)
                p=grids[0][y0:y1,x0:x1];q=grids[1][y0+uy:y1+uy,x0+ux:x1+ux]
                delta=np.abs(p-q)
                per_image.append([float(delta.mean()),float(np.mean((p>=.5)!=(q>=.5)))])
            values=np.asarray(per_image);key=f'{reference}_v{v[0]}_{v[1]}'
            raw[key]=values
            draws=np.random.default_rng(2027).integers(0,len(values),(2000,len(values)))
            ci=np.quantile(values[draws].mean(1),[.025,.975],axis=0)
            row={'reference':reference,'v':list(v),'u':list(u),'key':key,
                 'mean_abs_probability_difference':float(values[:,0].mean()),
                 'hard_disagreement_fraction':float(values[:,1].mean()),
                 'ci95':ci.tolist(),'pixels_per_image':support}
            rows.append(row);print(json.dumps({'event':'origin_consistency',**row}),flush=True)
    return {'status':'complete','original_names':frames.names,'rows':rows,
            'interpretation':'Geographically aligned common support; includes model and fixed-tiling/context sensitivity.'},raw

def train(args,train_frames,val_frames):
    study.seed_all(args.seed)
    protocol_hash=hashlib.sha256((ROOT/'configs/reference_task_v2.json').read_bytes()).hexdigest()
    code_hash=source_hash()
    name=f'v2_{args.mode}_s{args.seed}';out=ROOT/'runs'/name;out.mkdir(parents=True,exist_ok=True)
    model=study.load_model(args.initial)
    opt=torch.optim.SGD(model.parameters(),lr=args.lr,momentum=.9,weight_decay=.0005)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda ep:max(0.,1-ep/args.epochs))
    dataset=ReferenceTiles(train_frames,True,args.mode,args.seed)
    start=0;best=-1.;history=[]
    if (out/'last.pt').exists():
        ckpt=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        assert ckpt['protocol_sha256']==protocol_hash,'Frozen v2 protocol changed'
        assert ckpt['source_sha256']==code_hash,'Scientific code changed during resume'
        for k in ['mode','seed','epochs','batch','lr','initial']:assert ckpt['args'][k]==getattr(args,k),k
        model.load_state_dict(ckpt['model']);opt.load_state_dict(ckpt['optimizer']);scheduler.load_state_dict(ckpt['scheduler'])
        start=ckpt['epoch']+1;best=ckpt['best_val_panel_f1']
        history=json.loads((out/'history.json').read_text())
        random.setstate(ckpt['rng_python']);np.random.set_state(ckpt['rng_numpy']);torch.set_rng_state(ckpt['rng_torch'])
        torch.cuda.set_rng_state_all(ckpt['rng_cuda'])
    study.write_json(out/'config.json',{'args':vars(args),'protocol_sha256':protocol_hash,'source_sha256':code_hash})
    for epoch in range(start,args.epochs):
        tic=time.time();dataset.epoch=epoch;model.train();loss_sum=0.;n=0;torch.cuda.reset_peak_memory_stats()
        for step,(x,y,mask,image,index) in enumerate(study.loader(dataset,args.batch,True,args.seed+epoch)):
            source,ref,y,mask=unpack(x,y,mask);opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(source,ref)[:,:,32:288,32:288]
                loss=(F.cross_entropy(logits,y,reduction='none')*mask).sum()/mask.sum()
            loss.backward();opt.step();loss_sum+=loss.item()*len(x);n+=len(x)
            if step%200==0:print(json.dumps({'event':'v2_train_step','name':name,'epoch':epoch+1,'step':step,'loss':loss.item(),'elapsed_s':time.time()-tic}),flush=True)
        scheduler.step();val=None;improved=False
        if (epoch+1)%5==0 or epoch+1==args.epochs:
            val=evaluate_panel(model,val_frames,panel('validation'),args.batch)['score']
            improved=val>best
            if improved:best=val
        row={'epoch':epoch+1,'loss':loss_sum/n,'val_panel_f1':val,'seconds':time.time()-tic,
             'peak_gpu_gib':torch.cuda.max_memory_allocated()/2**30};history.append(row)
        ckpt={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),
              'epoch':epoch,'best_val_panel_f1':best,'protocol_sha256':protocol_hash,'source_sha256':code_hash,'args':vars(args),
              'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),'rng_torch':torch.get_rng_state(),
              'rng_cuda':torch.cuda.get_rng_state_all()}
        temp=out/'last.tmp';torch.save(ckpt,temp);temp.replace(out/'last.pt')
        if improved:
            temp=out/'best.tmp';torch.save({'model':model.state_dict(),'epoch':epoch,'best_val_panel_f1':best,
                'protocol_sha256':protocol_hash,'source_sha256':code_hash,'args':vars(args)},temp);temp.replace(out/'best.pt')
        study.write_json(out/'history.json',history)
        study.write_json(out/'progress.json',{'status':'training','name':name,'best_val_panel_f1':best,**row})
        print(json.dumps({'event':'v2_epoch_complete','name':name,**row}),flush=True)
    study.write_json(out/'progress.json',{'status':'complete','name':name,'epochs':args.epochs,'best_val_panel_f1':best})
    del model,opt;torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['selfcheck','evaluate','consistency','train','batch'])
    p.add_argument('--data',default=str(ROOT/'data/LEVIR-CD'));p.add_argument('--split',default='val')
    p.add_argument('--limit-images',type=int,default=0);p.add_argument('--name',default='official_v2_val')
    p.add_argument('--checkpoint',default=DEFAULT_INITIAL);p.add_argument('--initial',default=DEFAULT_INITIAL)
    p.add_argument('--panel',choices=['pilot','validation','full','external'],default='pilot')
    p.add_argument('--methods',nargs='+',choices=['none','phase','oracle','chrono_none','chrono_phase','chrono_oracle','chrono_ecc','chrono_ecc_rel'],default=['none','phase','oracle','chrono_phase','chrono_oracle'])
    p.add_argument('--mode',choices=['canonical_clean','relative_only','reference_only','origin_only','reference_balanced'],default='reference_balanced')
    p.add_argument('--epochs',type=int,default=30);p.add_argument('--batch',type=int,default=16)
    p.add_argument('--lr',type=float,default=.0005);p.add_argument('--seed',type=int,default=2027)
    p.add_argument('--resume-evaluation',action='store_true')
    p.add_argument('--threshold-counts',action='store_true',help='R0: also save per-image counts at thresholds 0.1-0.9 (per_image_counts_thresholds.npz); default off')
    args=p.parse_args()
    if args.action=='selfcheck':
        print(json.dumps(self_check()));model=study.load_model(DEFAULT_INITIAL)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            out=model(torch.zeros((2,3,320,320),device='cuda'),torch.zeros((2,3,320,320),device='cuda'))
        assert out.shape==(2,2,320,320),out.shape
        print('V2_MODEL_SHAPE_CHECK_PASS');return
    if args.action in ('evaluate','consistency'):
        out=ROOT/'results'/args.name;out.mkdir(parents=True,exist_ok=True)
        checkpoint_hash=hashlib.sha256(pathlib.Path(args.checkpoint).read_bytes()).hexdigest()
        evaluation_spec={k:getattr(args,k) for k in ['action','data','split','panel','methods','limit_images','batch','seed']}
        if args.threshold_counts:evaluation_spec['threshold_counts']=True
        if args.resume_evaluation and (out/'metrics.json').exists():
            old=json.loads((out/'metrics.json').read_text())
            if old.get('status')=='complete' and old.get('checkpoint_sha256')==checkpoint_hash and old.get('source_sha256')==source_hash() and old.get('evaluation_spec')==evaluation_spec:
                print('UNCHANGED_EVALUATION_COMPLETE',args.name);return
        study.seed_all(args.seed);frames=Frames(pathlib.Path(args.data)/args.split,args.limit_images)
        model=study.load_model(args.checkpoint)
        if args.action=='evaluate':result=evaluate_panel(model,frames,panel(args.panel),args.batch,args.methods,2000,out,args.threshold_counts)
        else:
            result,raw=origin_consistency(model,frames,args.batch)
            np.savez_compressed(out/'per_image_consistency.npz',**raw)
        result.update({'dataset':args.data,'split':args.split,'checkpoint':args.checkpoint,
                       'checkpoint_sha256':checkpoint_hash,'evaluation_spec':evaluation_spec,
                       'protocol_sha256':hashlib.sha256((ROOT/'configs/reference_task_v2.json').read_bytes()).hexdigest(),
                       'source_sha256':source_hash(),
                       'pilot_subset':bool(args.limit_images)})
        study.write_json(out/'metrics.json',result)
    else:
        train_frames=Frames(pathlib.Path(args.data)/'train');val_frames=Frames(pathlib.Path(args.data)/'val')
        modes=['canonical_clean','relative_only','reference_only','origin_only','reference_balanced'] if args.action=='batch' else [args.mode]
        for mode in modes:args.mode=mode;train(args,train_frames,val_frames)
        study.write_json(ROOT/'results/training_complete.json',{'status':'complete','modes':modes,'time':time.time()})

if __name__=='__main__':main()
