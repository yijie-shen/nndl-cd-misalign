"""Download the original LEVIR-CD release, verify SHA256, and audit its official split."""
import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import time
import zipfile
import requests

FILES = {
    'train': (1721956862, 'ee3a65a73d2ae88f691ff342a7124f8c8b573eb9b9ec1dd67582ebde3fa87625'),
    'val': (246152048, '0739bb257b0237631e58d196da6530bc82ff2eb5acb8056cd8444d2f94d058c7'),
    'test': (496305323, '0bdf73ebd220f392fd58dea8b6cb0e369a8d8d2f59c29827d2349178e3131287'),
}
URL = 'https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/resolve/main/{}.zip'

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def download(root, split):
    size, expected = FILES[split]
    target = root / 'archives' / f'{split}.zip'
    target.parent.mkdir(parents=True, exist_ok=True)
    if not (target.exists() and target.stat().st_size == size):
        part = target.with_suffix('.zip.part')
        for attempt in range(5):
            try:
                offset = part.stat().st_size if part.exists() else 0
                with requests.get(URL.format(split), params={'download': 'true', 'request_time': int(time.time())},
                                  headers={'Range': f'bytes={offset}-'} if offset else {},
                                  stream=True, timeout=(20, 90)) as r:
                    r.raise_for_status()
                    if r.status_code != 206:
                        offset = 0
                    last = time.monotonic()
                    with part.open('ab' if offset else 'wb') as f:
                        for block in r.iter_content(4 << 20):
                            f.write(block)
                            offset += len(block)
                            if time.monotonic() - last > 25:
                                print(f'DOWNLOAD {split} {offset}/{size}', flush=True)
                                last = time.monotonic()
                if part.stat().st_size != size:
                    raise ValueError(f'{split}: size mismatch')
                part.replace(target)
                break
            except Exception as e:
                print(f'RETRY {split} {attempt+1} {type(e).__name__}: {e}', flush=True)
                if attempt == 4:
                    raise
                time.sleep(2)
    actual = sha256(target)
    if actual != expected:
        raise ValueError(f'{split}: SHA256 mismatch')
    print(f'VERIFIED {split} {target.stat().st_size} bytes', flush=True)
    return target

def audit_extract(root, split):
    from PIL import Image
    import numpy as np
    archive = root / 'archives' / f'{split}.zip'
    actual_hash = sha256(archive)
    assert actual_hash == FILES[split][1], (split,'archive hash mismatch')
    dest = root / 'LEVIR-CD' / split
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        entries = [x for x in z.infolist() if not x.is_dir() and not x.filename.startswith('__MACOSX/')]
        for info in entries:
            parts = pathlib.PurePosixPath(info.filename).parts
            category = next((p for p in parts[:-1] if p in ('A','B','label')), None)
            if category is None:
                continue
            name = pathlib.PurePosixPath(info.filename).name
            path = dest / category / name
            path.parent.mkdir(exist_ok=True)
            if not path.exists() or path.stat().st_size != info.file_size:
                with z.open(info) as src, path.open('wb') as out:
                    import shutil
                    shutil.copyfileobj(src,out)
        uncompressed = sum(i.file_size for i in entries)
    groups = {c: sorted(p.name for p in (dest/c).glob('*.png')) for c in ('A','B','label')}
    assert groups['A'] == groups['B'] == groups['label'], (split, 'unpaired files')
    expected = {'train':445,'val':64,'test':128}[split]
    assert len(groups['A']) == expected, (split, len(groups['A']))
    positive = 0
    raw_hist = np.zeros(256,dtype=np.int64)
    hashes=[]
    for name in groups['A']:
        with Image.open(dest/'A'/name) as a, Image.open(dest/'B'/name) as b, Image.open(dest/'label'/name) as y:
            assert a.size == b.size == y.size == (1024,1024)
            arr=np.array(y)
            assert arr.ndim==2 and arr.dtype==np.uint8, (name,arr.shape,arr.dtype)
            raw_hist+=np.bincount(arr.ravel(),minlength=256)
            # Match the official BIT loader's `label // 255` exactly.
            positive+=int((arr==255).sum())
        hashes.append(hashlib.sha256(((dest/'A'/name).read_bytes() + (dest/'B'/name).read_bytes())).hexdigest())
    row={'split':split, 'pairs':len(groups['A']), 'resolution':[1024,1024],
         'archive_bytes':archive.stat().st_size, 'uncompressed_bytes':uncompressed,
         'sha256':actual_hash, 'positive_pixels':positive,
         'positive_fraction':positive/(expected*1024*1024),
         'label_mapping':'uint8 // 255, exactly matching official BIT loader',
         'raw_label_histogram':{str(i):int(v) for i,v in enumerate(raw_hist) if v},
         'nonbinary_raw_pixels':int(raw_hist[1:255].sum()),
         'names':groups['A'], 'pair_hashes':hashes}
    return row

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,default=pathlib.Path('data'))
    p.add_argument('--download-only',action='store_true');p.add_argument('--extract-only',action='store_true')
    p.add_argument('--split',nargs='+',default=['train','val','test']);args=p.parse_args()
    if not args.extract_only:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda s: download(args.root,s),args.split))
    if not args.download_only:
        rows=[audit_extract(args.root,s) for s in args.split]
        for i,a in enumerate(rows):
            for b in rows[i+1:]:
                assert not set(a['names']) & set(b['names']), 'overlapping split filenames'
                assert not set(a['pair_hashes']) & set(b['pair_hashes']), 'duplicate image pairs across splits'
        manifest={'source':URL,'created_unix':time.time(),'splits':rows}
        (args.root/'audit.json').write_text(json.dumps(manifest,indent=2))
        print(json.dumps({s['split']:{k:v for k,v in s.items() if k not in ('names','pair_hashes')} for s in rows},indent=2))
