"""Paths and atomic writes. The repository itself never stores the online cache."""
from pathlib import Path
import csv, gzip, hashlib, json, os

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
WORK = Path(os.environ.get('STUDY320_HOME', PUBLIC / 'work' / 'study320')).resolve()
CACHE = WORK / 'cache'
BASE = PUBLIC / 'data' / 'sd3'
DATA = WORK / '题库'
TABLE = WORK / '统计'
STATIC_ROOT = Path(os.environ['STUDY320_STATIC']).resolve() if os.environ.get('STUDY320_STATIC') else None

def init():
    for root in [DATA, TABLE, CACHE]:
        root.mkdir(exist_ok=True,parents=True)

def read(p):
    with (gzip.open(p,'rt',encoding='utf-8-sig') if str(p).endswith('.gz') else open(p,encoding='utf-8-sig')) as f:
        return json.load(f)

def serial(x):
    return x.item() if hasattr(x,'item') else dict(x)

def write(p, data):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.pending')
    b=json.dumps(data,ensure_ascii=False,allow_nan=False,default=serial,indent=None if p.suffix=='.gz' else 2).encode()
    tmp.write_bytes(gzip.compress(b,compresslevel=4,mtime=0) if p.suffix=='.gz' else b)
    tmp.replace(p)

def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def table(p, items):
    items=list(items)
    assert items
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.pending')
    with open(tmp,'w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
    tmp.replace(p)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def hashjson(v):
    return hashlib.sha256(json.dumps(v,ensure_ascii=False).encode('utf8')).hexdigest()
