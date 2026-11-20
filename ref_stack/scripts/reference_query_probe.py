"""Same observed image pair, two reference queries; imports the frozen evaluator."""
import argparse
import hashlib
import json
import pathlib
import numpy as np
import reference_study as rs
import study

ROOT=pathlib.Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'configs/reference_query_addendum.json'

def conditions():
    config=json.loads(PROTOCOL.read_text())
    result=[]
    for vx,vy in config['translations']:
        result.extend([rs.condition('B',v=(vx,vy)),rs.condition('A',u=(vx,vy),v=(-vx,-vy))])
    return result

def input_identity_check():
    # Fully random originals and labels make any input/context or sign mismatch
    # observable; check all cores including frame borders and the largest shift.
    rng=np.random.default_rng(44)
    a=rng.integers(0,256,(1024,1024,3),dtype=np.uint8)
    b=rng.integers(0,256,(1024,1024,3),dtype=np.uint8)
    y=rng.integers(0,2,(1024,1024),dtype=np.uint8)
    pairs=conditions()
    for cb,ca in zip(pairs[::2],pairs[1::2]):
        for row in range(4):
            for col in range(4):
                xb=rs.sample(a,b,y,row*256,col*256,cb['reference'],cb['u'],cb['v'])
                xa=rs.sample(a,b,y,row*256,col*256,ca['reference'],ca['u'],ca['v'])
                assert np.array_equal(xb[0],xa[1]) and np.array_equal(xb[1],xa[0])
                assert np.array_equal(xb[3],xa[3])
    return {'status':'PASS','pairs':len(pairs)//2,'cores_per_pair':16,
            'check':'Exact input swap, including halo and frame padding; identical chronology and scoring mask.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--selfcheck',action='store_true')
    p.add_argument('--checkpoint',default=rs.DEFAULT_INITIAL);p.add_argument('--name',default='official_fixed_observation_val')
    p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--limit-images',type=int,default=0)
    p.add_argument('--methods',nargs='+',choices=['none','chrono_none','chrono_phase','chrono_oracle','chrono_ecc','chrono_ecc_rel'],default=['none'])
    p.add_argument('--threshold-counts',action='store_true',help='R0: also save per-image counts at thresholds 0.1-0.9; default off')
    args=p.parse_args();check=input_identity_check()
    if args.selfcheck:print(json.dumps(check));return
    digest=lambda path:hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    code_hash=hashlib.sha256(pathlib.Path(__file__).read_bytes()+PROTOCOL.read_bytes()+rs.source_hash().encode()).hexdigest()
    checkpoint_hash=digest(args.checkpoint)
    out=ROOT/'results'/args.name;out.mkdir(parents=True,exist_ok=True)
    spec={k:getattr(args,k) for k in ['split','methods','limit_images']}
    if args.threshold_counts:spec['threshold_counts']=True
    if (out/'metrics.json').exists():
        old=json.loads((out/'metrics.json').read_text())
        if old.get('status')=='complete' and old.get('source_sha256')==code_hash and old.get('checkpoint_sha256')==checkpoint_hash and old.get('query_spec')==spec:
            print('FIXED_OBSERVATION_ALREADY_COMPLETE',args.name);return
    study.seed_all(2027);frames=rs.Frames(ROOT/'data/LEVIR-CD'/args.split,args.limit_images)
    model=study.load_model(args.checkpoint)
    result=rs.evaluate_panel(model,frames,conditions(),16,args.methods,2000,out,args.threshold_counts)
    result.update({'task':'fixed_observation_reference_query','split':args.split,'query_spec':spec,
        'pilot_subset':bool(args.limit_images),'checkpoint':args.checkpoint,'checkpoint_sha256':checkpoint_hash,
        'protocol_sha256':digest(PROTOCOL),'source_sha256':code_hash,'frozen_base_source_sha256':rs.source_hash(),
        'input_identity_check':check})
    paired=[]
    raw=dict(np.load(out/'per_image_counts.npz'))
    draws=np.random.default_rng(2027).integers(0,len(frames.names),(2000,len(frames.names)))
    def f1(c):return 2*c[...,3]/np.maximum(2*c[...,3]+c[...,1]+c[...,2],1)
    conds=conditions();lookup={r['key']:r for r in result['rows']}
    for cb,ca in zip(conds[::2],conds[1::2]):
        for method in args.methods:
            kb=cb['key']+'_'+method;ka=ca['key']+'_'+method
            boots=np.minimum(f1(raw[kb][draws].sum(1)),f1(raw[ka][draws].sum(1)))
            paired.append({'observed_A_translation':cb['v'],'method':method,
                'reference_B_f1':lookup[kb]['f1'],'reference_A_f1':lookup[ka]['f1'],
                'minimum_reference_f1':min(lookup[kb]['f1'],lookup[ka]['f1']),
                'minimum_reference_f1_ci95':np.quantile(boots,[.025,.975]).tolist()})
    result['paired_queries']=paired;study.write_json(out/'metrics.json',result)
    print('FIXED_OBSERVATION_QUERY_COMPLETE',args.name)

if __name__=='__main__':main()
