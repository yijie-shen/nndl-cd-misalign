"""Fetch and audit the S2Looking held-out split; keep external labels out of tuning."""
import concurrent.futures
import hashlib
import io
import json
import pathlib
import time
import requests
import numpy as np
from PIL import Image

ROOT=pathlib.Path(__file__).resolve().parents[1]

def fetch(row):
    folder=ROOT/'data/S2Looking/parquet';folder.mkdir(parents=True,exist_ok=True)
    dest=folder/pathlib.PurePosixPath(row['path']).name
    if not (dest.exists() and dest.stat().st_size==row['size']):
        part=dest.with_suffix('.part')
        for attempt in range(5):
            try:
                offset=part.stat().st_size if part.exists() else 0
                url='https://huggingface.co/datasets/EVER-Z/torchange_s2looking/resolve/main/'+row['path']
                with requests.get(url,params={'download':'true','fresh':int(time.time())},stream=True,
                    headers={'Range':f'bytes={offset}-'} if offset else {},timeout=(20,90)) as r:
                    r.raise_for_status()
                    if r.status_code!=206:offset=0
                    last=time.monotonic()
                    with part.open('ab' if offset else 'wb') as f:
                        for block in r.iter_content(4<<20):
                            f.write(block);offset+=len(block)
                            if time.monotonic()-last>25:
                                print('EXTERNAL_DOWNLOAD',dest.name,offset,row['size'],flush=True);last=time.monotonic()
                assert part.stat().st_size==row['size']
                part.replace(dest);break
            except Exception as e:
                print('RETRY',dest.name,attempt,type(e).__name__,flush=True)
                if attempt==4:raise
                time.sleep(2)
    h=hashlib.sha256()
    with dest.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    assert h.hexdigest()==row['sha256'],(dest,'hash mismatch')
    print('EXTERNAL_VERIFIED',dest.name,flush=True)
    return dest

def main():
    import pyarrow.parquet as pq
    cfg=json.loads((ROOT/'configs/s2looking_external.json').read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:files=list(pool.map(fetch,cfg['files']))
    out=ROOT/'data/S2Looking/test'
    for c in ['A','B','label']:(out/c).mkdir(parents=True,exist_ok=True)
    names=[];hist={};image_hashes=[]
    for path in files:
        parquet=pq.ParquetFile(path)
        print('EXTERNAL_SCHEMA',str(parquet.schema_arrow),flush=True)
        assert set(['t1_image','t2_image','change_mask','image_name']).issubset(parquet.schema_arrow.names)
        for batch in parquet.iter_batches(batch_size=16):
            for row in batch.to_pylist():
                name=pathlib.PurePosixPath(row['image_name']).name
                assert name.endswith('.png') and name not in names,name
                pair=hashlib.sha256()
                for key,category in [('t1_image','A'),('t2_image','B'),('change_mask','label')]:
                    data=row[key]['bytes'];assert data is not None
                    img=Image.open(io.BytesIO(data));assert img.size==(1024,1024)
                    if category=='label':
                        arr=np.array(img.convert('L'));values,counts=np.unique(arr,return_counts=True)
                        for v,c in zip(values,counts):hist[str(int(v))]=hist.get(str(int(v)),0)+int(c)
                        assert set(values).issubset({0,1,255}),(name,values)
                        Image.fromarray((arr>0).astype('uint8')*255).save(out/category/name)
                    else:
                        img.convert('RGB').save(out/category/name);pair.update(data)
                names.append(name);image_hashes.append(pair.hexdigest())
    assert len(names)==cfg['expected_pairs']
    levir=json.loads((ROOT/'data/audit.json').read_text())
    known={h for split in levir['splits'] for h in split['pair_hashes']}
    duplicate_bytes=len(known & set(image_hashes))
    assert duplicate_bytes==0,'An encoded image pair also appears in LEVIR'
    # Byte-hash screening is informative; it is not a proof of geographic disjointness.
    receipt={'dataset':'S2Looking','split':'test','pairs':len(names),'download_bytes':cfg['total_download_bytes'],
        'source':cfg['mirror'],'raw_mask_histogram':hist,'mask_mapping':'nonzero->255; raw values restricted to {0,1,255}',
        'exact_encoded_pair_duplicates_with_levir':duplicate_bytes,
        'names':names,'provenance':'Third-party combined-mask mirror of the original S2Looking test split; no target training data downloaded.',
        'policy':'External evaluation only. No external labels in checkpoint selection or hyperparameter tuning.'}
    (ROOT/'evidence/s2looking_audit.json').write_text(json.dumps(receipt,indent=2))
    print('S2LOOKING_AUDIT_COMPLETE',len(names),flush=True)

if __name__=='__main__':main()
