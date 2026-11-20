"""Paired, original-image bootstrap comparisons for the frozen study endpoints."""
import json
import pathlib
import numpy as np

ROOT=pathlib.Path(__file__).resolve().parents[1]

def bootstrap_f1(c,draws):
    s=c[draws].sum(1)
    return 2*s[:,3]/np.maximum(2*s[:,3]+s[:,1]+s[:,2],1)

def main():
    paths={m:ROOT/f'results/ft_{m}_s2026/per_image_counts.npz' for m in ['clean','fixed','random']}
    if not all(p.exists() for p in paths.values()):
        print('Comparisons pending: all three final evaluations are required.');return
    data={m:np.load(p) for m,p in paths.items()}
    n=len(data['clean']['clean_0_none']);draws=np.random.default_rng(2026).integers(0,n,(2000,n))
    boot={m:{k:bootstrap_f1(v[k],draws) for k in v.files} for m,v in data.items()}
    def f1(c):
        s=c.sum(0);return 2*s[3]/max(2*s[3]+s[1]+s[2],1)
    point={m:{k:f1(v[k]) for k in v.files} for m,v in data.items()}
    def avg(d,mode,keys):return sum(d[mode][k] for k in keys)/len(keys)
    unseen=[f'P2_8_{d}' for d in ['left','up','down']]
    large=[f'P2_16_{d}' for d in ['right','left','up','down']]
    endpoints={
      'random_minus_fixed_unseen8':lambda d:avg(d,'random',unseen)-avg(d,'fixed',unseen),
      'fixed_directional_specialization_vs_clean':lambda d:
        (d['fixed']['P2_8_right']-d['clean']['P2_8_right'])-(avg(d,'fixed',unseen)-avg(d,'clean',unseen)),
      'fixed_minus_clean_clean_images':lambda d:d['fixed']['clean_0_none']-d['clean']['clean_0_none'],
      'random_minus_clean_clean_images':lambda d:d['random']['clean_0_none']-d['clean']['clean_0_none'],
      'random_minus_fixed_shift16':lambda d:avg(d,'random',large)-avg(d,'fixed',large)
    }
    result={'bootstrap_unit':'original 1024x1024 image','resamples':2000,'seed':2026,
            'note':'Conditional on these three checkpoints. No correction for multiple comparisons; exploratory course-project evidence, not variability across training seeds.',
            'comparisons':{}}
    for name,fn in endpoints.items():
        result['comparisons'][name]={'difference_pp':float(100*fn(point)),
                                     'ci95_pp':(100*np.quantile(fn(boot),[.025,.975])).tolist()}
    (ROOT/'results/comparisons.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
