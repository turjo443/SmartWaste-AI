"""Download original TrashNet and create one leakage-aware stratified split."""
import hashlib, shutil, zipfile, urllib.request
from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from core import CLASSES, transform

URLS = [
    'https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip?download=true',
    'https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip',
    'https://github.com/garythung/trashnet/raw/refs/heads/master/data/dataset-resized.zip',
]
EXPECTED = {'cardboard':403,'glass':501,'metal':410,'paper':594,'plastic':482,'trash':137}

def find_root(base):
    base = Path(base)
    for p in [base, *sorted(base.rglob('dataset-resized'))] if base.exists() else []:
        if p.is_dir() and all((p/c).is_dir() for c in CLASSES): return p
    if base.exists():
        for p in sorted(base.rglob('cardboard')):
            if p.is_dir() and all((p.parent/c).is_dir() for c in CLASSES): return p.parent
    return None

def safe_extract(archive,dest):
    dest=Path(dest).resolve(); dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            path=(dest/m.filename).resolve()
            if not path.is_relative_to(dest): raise ValueError('Unsafe archive entry')
        z.extractall(dest)

def get_dataset(data_dir, archive=None):
    data_dir=Path(data_dir); data_dir.mkdir(parents=True,exist_ok=True)
    if archive:
        safe_extract(archive,data_dir)
    root=find_root(data_dir)
    if root: return root
    cache=data_dir/'dataset-resized.zip'
    if not cache.exists():
        for url in URLS:
            tmp=cache.with_suffix('.part')
            try:
                print('Downloading TrashNet from:',url,flush=True)
                req=urllib.request.Request(url,headers={'User-Agent':'SmartWasteAI/1.0'})
                with urllib.request.urlopen(req,timeout=90) as response, tmp.open('wb') as f:
                    shutil.copyfileobj(response,f)
                if not zipfile.is_zipfile(tmp): raise ValueError('Response is not a ZIP archive')
                tmp.replace(cache); break
            except Exception as exc:
                print('Download failed:',exc,flush=True); tmp.unlink(missing_ok=True)
    if not cache.exists():
        raise RuntimeError('Download unavailable. Obtain dataset-resized.zip from the original TrashNet repository and run: python train.py --dataset-zip PATH')
    safe_extract(cache,data_dir)
    root=find_root(data_dir)
    if not root: raise RuntimeError('Archive does not contain all six TrashNet class folders')
    return root

def split_dataset(root, seed=42):
    root=Path(root); records=[]; rejected=[]; raw_counts={}
    for i,c in enumerate(CLASSES):
        files=sorted(p for p in (root/c).rglob('*') if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
        raw_counts[c]=len(files)
        for p in files:
            try:
                with Image.open(p) as im:
                    im=ImageOps.exif_transpose(im).convert('RGB')
                    digest=hashlib.sha256(f'{im.width}x{im.height}:'.encode()+im.tobytes()).hexdigest()
                records.append({'path':p.relative_to(root).as_posix(),'label':i,'class':c,'sha256_pixels':digest})
            except Exception as e: rejected.append({'path':str(p),'reason':str(e)})
    df=pd.DataFrame(records)
    if df.empty: raise ValueError('No readable images')
    conflicting=df.groupby('sha256_pixels').label.nunique(); bad=set(conflicting[conflicting>1].index)
    conflict_rows=int(df.sha256_pixels.isin(bad).sum())
    clean=df[~df.sha256_pixels.isin(bad)].copy()
    duplicates=int(clean.duplicated('sha256_pixels').sum())
    clean=clean.drop_duplicates('sha256_pixels').reset_index(drop=True)
    if len(clean)<60 or clean.label.value_counts().min()<10 or clean.label.nunique()!=len(CLASSES):
        raise ValueError('Too few usable images or insufficient classes for a valid split')
    tr,remain=train_test_split(clean,test_size=.30,stratify=clean.label,random_state=seed)
    va,te=train_test_split(remain,test_size=.50,stratify=remain.label,random_state=seed)
    result=pd.concat([tr.assign(split='train'),va.assign(split='validation'),te.assign(split='test')],ignore_index=True)
    assert result.sha256_pixels.is_unique
    audit={'source':'TrashNet (user-provided local folder or original archive)', 'expected_counts':EXPECTED,
           'raw_counts':raw_counts,'readable_images':len(df),'excluded_corrupt':len(rejected),
           'excluded_cross_label_duplicates':conflict_rows,'excluded_same_label_duplicates':duplicates,
           'usable_images':len(result),'seed':seed,'split_counts':result.split.value_counts().to_dict(),
           'rejected':rejected}
    return result,audit

class WasteDataset(Dataset):
    def __init__(self,root,rows,train=False,size=160):
        self.root=Path(root); self.rows=rows.reset_index(drop=True); self.tf=transform(train,size)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        row=self.rows.iloc[i]
        with Image.open(self.root/row.path) as im:
            x=self.tf(ImageOps.exif_transpose(im).convert('RGB'))
        return x,int(row.label)
