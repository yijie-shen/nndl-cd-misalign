"""Portable CPU/CUDA demo using the project's source/reference tile geometry."""
import argparse
import pathlib
import sys
import numpy as np
from PIL import Image
import torch

ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'upstream/BIT_CD'))
import models
from reference_geometry import sample

original_resnet=models.resnet18
def offline_resnet(*args,**kwargs):
    kwargs['pretrained']=False
    return original_resnet(*args,**kwargs)
models.resnet18=offline_resnet
from models.networks import BASE_Transformer

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--a',required=True);p.add_argument('--b',required=True)
    p.add_argument('--checkpoint',default=str(ROOT/'runs/v2_reference_balanced_s2027/best.pt'))
    p.add_argument('--reference',choices=['A','B'],default='B')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--out',default='demo_output');p.add_argument('--threads',type=int,default=2)
    args=p.parse_args();torch.set_num_threads(args.threads)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    a=np.array(Image.open(args.a).convert('RGB'));b=np.array(Image.open(args.b).convert('RGB'))
    assert a.shape==b.shape,'The two RGB images must have the same dimensions.'
    h,w=a.shape[:2];assert h%256==w%256==0,'Use dimensions divisible by 256 (benchmark: 1024x1024).'
    model=BASE_Transformer(input_nc=3,output_nc=2,token_len=4,resnet_stages_num=4,with_pos='learned',enc_depth=1,dec_depth=8,decoder_dim_head=8)
    ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    state=ckpt.get('model_G_state_dict',ckpt.get('model',ckpt.get('state_dict',ckpt)))
    model.load_state_dict(state,strict=True);model.to(device).eval()
    pred=np.zeros((h,w),dtype=np.uint8);valid=np.zeros((h,w),dtype=np.uint8)
    label=np.zeros((h,w),dtype=np.uint8)
    with torch.inference_mode():
        for y in range(0,h,256):
            for x in range(0,w,256):
                source,ref,_,mask=sample(a,b,label,y,x,args.reference)
                s=torch.from_numpy(source.transpose(2,0,1).copy()).unsqueeze(0).to(device).float()/127.5-1
                r=torch.from_numpy(ref.transpose(2,0,1).copy()).unsqueeze(0).to(device).float()/127.5-1
                result=model(s,r).argmax(1)[0,32:288,32:288].cpu().numpy().astype(np.uint8)
                pred[y:y+256,x:x+256]=result*255;valid[y:y+256,x:x+256]=mask.astype(np.uint8)*255
    out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
    Image.fromarray(pred).save(out/'prediction.png');Image.fromarray(valid).save(out/'valid_region.png')
    base=a if args.reference=='A' else b;overlay=base.copy();positive=(pred>0)&(valid>0)
    overlay[positive]=(base[positive]*.45+np.array([255,40,40])*.55).astype(np.uint8)
    Image.fromarray(overlay).save(out/'overlay.png')
    print(f'DONE device={device}, reference={args.reference}, output={out.resolve()}')

if __name__=='__main__':main()
