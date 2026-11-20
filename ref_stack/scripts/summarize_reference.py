"""Analyze the prespecified v2 experiment. Never pick a seed or checkpoint here."""
import argparse
import json
import pathlib
import numpy as np

ROOT=pathlib.Path(__file__).resolve().parents[1]
MODES=['canonical_clean','relative_only','reference_only','origin_only','reference_balanced']
SEEDS=[2027,2028]

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)

def f1(counts):
    return 2*counts[...,3]/np.maximum(2*counts[...,3]+counts[...,1]+counts[...,2],1)

def aggregate(rows):
    lookup={(r['reference'],tuple(r['u']),tuple(r['v'])):r for r in rows}
    result=[]
    for row in rows:
        clean=lookup.get((row['reference'],tuple(row['u']),(0,0)))
        result.append({'key':row['key'],'reference':row['reference'],'u':row['u'],'v':row['v'],
            'f1':row['f1'],'iou':row['iou'],
            'reference_specific_drop_pp':100*(row['f1']-clean['f1']) if clean else None})
    return result

def grouped(rows):
    groups={}
    for r in rows:
        vx,vy=r['v']
        shift='diagonal_8.49' if vx and vy else f'cardinal_{max(abs(vx),abs(vy))}'
        label=f"ref{r['reference']}_origin{r['u'][0]}_{r['u'][1]}_{shift}"
        groups.setdefault(label,[]).append(r['f1'])
    return {k:{'mean_direction_f1':float(np.mean(v)),'worst_direction_f1':min(v),'tested_directions':len(v)} for k,v in groups.items()}

def analyze(folder):
    summary={'status':'incomplete','inference_limit':'Two fixed training seeds. Image bootstrap is conditional on these trained models, not a confidence interval over training randomness.',
             'seeds':SEEDS,'models':{},'paired_contrasts':{},'registration_comparisons':{},'missing':[]}
    datasets={}
    for domain,suffix in [('levir','test'),('s2looking','s2looking')]:
        datasets[domain]={}
        for mode in MODES:
            for seed in SEEDS:
                name=f'v2_{mode}_s{seed}_{suffix}';path=folder/name/'metrics.json'
                if not path.exists():summary['missing'].append(name);continue
                d=json.loads(path.read_text());assert d['status']=='complete' and not d.get('pilot_subset')
                assert d['split']=='test'
                n=128 if domain=='levir' else 1000
                assert d['original_images']==n and len(d['original_names'])==n
                counts=dict(np.load(path.parent/'per_image_counts.npz'))
                rows=[r for r in d['rows'] if r['method']=='none']
                assert len(rows)==(58 if domain=='levir' else 8)
                for row in rows:
                    c=counts[row['key']];assert c.shape==(n,4) and np.all(c.sum(1)==960*960)
                    assert abs(float(f1(c.sum(0)))-row['f1'])<1e-10
                entry={'domain':domain,'mode':mode,'seed':seed,'conditions':aggregate(rows),
                    'direction_groups':grouped(rows),
                    'mean_condition_f1':float(np.mean([r['f1'] for r in rows])),
                    'worst_condition_f1':min(r['f1'] for r in rows)}
                summary['models'][name]=entry
                datasets[domain][(mode,seed)]=(d,counts)
        if len(datasets[domain])!=10:continue
        data=datasets[domain];first=data[(MODES[0],SEEDS[0])][0]
        keys=[r['key'] for r in first['rows'] if r['method']=='none'];names=first['original_names']
        for d,counts in data.values():
            assert d['original_names']==names
            assert [r['key'] for r in d['rows'] if r['method']=='none']==keys
        draws=np.random.default_rng(2027).integers(0,len(names),(2000,len(names)))
        contrasts=[]
        weights={
            'reference_main_effect':{'reference_only':.5,'relative_only':-.5,'reference_balanced':.5,'origin_only':-.5},
            'origin_main_effect':{'origin_only':.5,'relative_only':-.5,'reference_balanced':.5,'reference_only':-.5},
            'reference_x_origin_interaction':{'reference_balanced':1.,'reference_only':-1.,'origin_only':-1.,'relative_only':1.},
            'combined_vs_relative':{'reference_balanced':1.,'relative_only':-1.},
            'relative_vs_clean':{'relative_only':1.,'canonical_clean':-1.}}
        for key in keys:
            values={};boots={}
            for mode in MODES:
                cs=[data[(mode,seed)][1][key] for seed in SEEDS]
                values[mode]=float(np.mean([f1(c.sum(0)) for c in cs]))
                boots[mode]=np.mean([f1(c[draws].sum(1)) for c in cs],axis=0)
            for label,w in weights.items():
                delta=sum(values[m]*v for m,v in w.items())
                boot=sum(boots[m]*v for m,v in w.items())
                contrasts.append({'condition':key,'contrast':label,'delta_pp':100*delta,
                    'paired_image_ci95_pp':(100*np.quantile(boot,[.025,.975])).tolist()})
        summary['paired_contrasts'][domain]=contrasts
        # Compare against a registration pipeline with the SAME clean fine-tuned
        # initialization/epoch budget, rather than only a frozen official model.
        regfiles=[folder/f'v2_canonical_clean_s{s}_{"internal" if domain=="levir" else "external"}_registration' for s in SEEDS]
        if not all((p/'metrics.json').exists() for p in regfiles):continue
        regs=[]
        for seed,p in zip(SEEDS,regfiles):
            d=json.loads((p/'metrics.json').read_text());assert d['status']=='complete'
            assert d['original_names']==names
            regs.append((d,dict(np.load(p/'per_image_counts.npz'))))
        comparisons=[]
        for row in regs[0][0]['rows']:
            base=f"{row['reference']}_u{row['u'][0]}_{row['u'][1]}_v{row['v'][0]}_{row['v'][1]}"
            learned_key=base+'_none';reg_key=base+'_'+row['method']
            differences=[];bootstrap=[]
            for seed,(_,counts) in zip(SEEDS,regs):
                a=data[('reference_balanced',seed)][1][learned_key];b=counts[reg_key]
                assert a.shape==b.shape==(len(names),4)
                assert np.all(b.sum(1)==960*960)
                differences.append(float(f1(a.sum(0))-f1(b.sum(0))))
                bootstrap.append(f1(a[draws].sum(1))-f1(b[draws].sum(1)))
            comparisons.append({'condition':base,'comparison':'reference_balanced_minus_clean_'+row['method'],
                'seed_differences_pp':[100*x for x in differences],
                'mean_difference_pp':100*float(np.mean(differences)),
                'paired_image_ci95_pp':(100*np.quantile(np.mean(bootstrap,axis=0),[.025,.975])).tolist()})
        summary['registration_comparisons'][domain]=comparisons
    controls=['official_internal_controls','official_external_controls']+['v1_'+m+'_v2_test' for m in ['clean','fixed','random']]
    controls += [f'v2_canonical_clean_s{s}_{d}_registration' for s in SEEDS for d in ['internal','external']]
    for name in controls:
        p=folder/name/'metrics.json'
        if not p.exists():summary['missing'].append(name)
        else:assert json.loads(p.read_text())['status']=='complete',name
    # Additional diagnostic artifacts have their own completion checks.
    for name in ['official_origin_consistency']+[f'v2_{m}_s{s}_origin_consistency' for m in MODES for s in SEEDS]:
        p=folder/name/'metrics.json'
        if not p.exists():summary['missing'].append(name)
        else:assert json.loads(p.read_text())['status']=='complete',name
    if not summary['missing']:summary['status']='complete'
    write(folder/'reference_summary.json',summary)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results-root',type=pathlib.Path)
    p.add_argument('--require-complete',action='store_true');args=p.parse_args()
    folder=args.results_root or (ROOT/'results/reference_v2' if (ROOT/'results/reference_v2').exists() else ROOT/'results')
    d=analyze(folder);print(json.dumps({'status':d['status'],'models':len(d['models']),'missing':d['missing']}))
    if args.require_complete and d['status']!='complete':raise SystemExit(2)
