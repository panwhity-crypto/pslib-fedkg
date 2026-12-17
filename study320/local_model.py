"""Cache-only replay by default. Model requests require an explicitly attached budget client."""
import base64
import contextvars
import hashlib
import json
import os
import re
import sqlite3
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from paths320 import WORK, CACHE, STATIC_ROOT, PUBLIC, HERE, hashjson, read

NODE_MODEL=CENTER_MODEL=SUM_MODEL=EVAL_MODEL="qwen-flash"
VL_MODEL="qwen3-vl-plus"
EMB_MODEL="text-embedding-v4"
METER=threading.local()
_meter_lock=threading.RLock()
_METER_LOCK=_meter_lock
SCOPE=contextvars.ContextVar("scope",default="archive")
QUESTION=contextvars.ContextVar("question",default="")
RUN=contextvars.ContextVar("run",default="")
ARCHIVES={}
if STATIC_ROOT:
    ARCHIVES={x:STATIC_ROOT/(x+".sqlite") for x in ["history","query"] if (STATIC_ROOT/(x+".sqlite")).exists()}
STATIC=WORK/"cache"/"query.sqlite"
CREATE=threading.Lock()
COUNTS=Counter()
REMOTE=None
ACTIVE_LOG=contextvars.ContextVar("log",default=None)
STORES={}
def _meter(prompt, system, out):
    m = getattr(METER, "chars", None)
    if m is None:
        return
    with _METER_LOCK:
        _meter_add(m, prompt, system, out)

def _meter_add(m, prompt, system, out):
    role = getattr(METER, "role", "other")
    n_in = len(prompt) + len(system or "")
    m[role + "_in"] = m.get(role + "_in", 0) + n_in
    m[role + "_out"] = m.get(role + "_out", 0) + len(out or "")
    nid = getattr(METER, "node", None)
    if role == "node" and nid:
        pn = m.setdefault("per_node", {})
        pn[nid] = pn.get(nid, 0) + n_in + len(out or "")

def parse_json(s, default=None):
    if not s: return default
    s = s.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if m: s = m.group(1)
    for a, b in (("{", "}"), ("[", "]")):
        i, j = s.find(a), s.rfind(b)
        if i != -1 and j > i:
            try: return json.loads(s[i:j + 1])
            except Exception: pass
    return default

def pmap(fn,items,workers=16):
    items=list(items)
    if not items:
        return []
    if len(items)==1:
        return [contextvars.copy_context().run(fn,items[0])]
    with ThreadPoolExecutor(max_workers=min(workers,len(items),8)) as pool:
        futures=[pool.submit(contextvars.copy_context().run,fn,x) for x in items]
        return [f.result() for f in futures]

def cache(name):
    if name in STORES:
        return STORES[name]
    with CREATE:
        if name not in STORES:
            if name in ARCHIVES:
                s=sqlite3.connect(ARCHIVES[name].as_uri()+"?mode=ro&immutable=1",uri=True,check_same_thread=False)
                s.execute("pragma query_only=ON")
            else:
                s=sqlite3.connect(STATIC,timeout=90,check_same_thread=False)
                s.execute("pragma journal_mode=WAL")
                s.execute("create table if not exists c(k TEXT primary key, v TEXT NOT NULL)")
                s.commit()
            STORES[name]=s
    return STORES[name]

def find(k,scope):
    stores=list(ARCHIVES) if scope=="archive" else ["new",*ARCHIVES] if scope=="static" else ["new"]
    with _meter_lock:
        for name in stores:
            row=cache(name).execute("select v from c where k=?",(k,)).fetchone()
            if row is not None:
                COUNTS[name]+=1
                return row[0],name
    return None,"miss"

def put(pairs):
    with _meter_lock:
        s=cache("new")
        with s:
            s.executemany("insert or ignore into c values(?,?)",pairs)

def log_event(data):
    events=ACTIVE_LOG.get()
    if events is not None:
        events.append(data)

class Missing(RuntimeError):
    pass

def recover_extraction(text):
    """Preserve complete items in a truncated top-level KG response; never infer missing text."""
    decoder=json.JSONDecoder()
    s=text.strip()
    if not s.startswith("{"):
        return {}
    pos=1
    result={}
    while pos<len(s):
        prefix=re.match(r'\s*,?\s*"(summary|entities|relations)"\s*:\s*',s[pos:])
        if not prefix:
            break
        name=prefix.group(1)
        pos+=prefix.end()
        if name=="summary":
            try:
                val,pos=decoder.raw_decode(s,pos)
            except ValueError:
                break
            if isinstance(val,str):
                result[name]=val
        else:
            if s[pos:pos+1]!="[":
                break
            pos+=1
            result[name]=[]
            while pos<len(s):
                pos+=re.match(r"\s*,?\s*",s[pos:]).end()
                if s[pos:pos+1]=="]":
                    pos+=1
                    break
                try:
                    val,pos=decoder.raw_decode(s,pos)
                except ValueError:
                    return result
                if isinstance(val,dict):
                    result[name].append(val)
    return result

_gates=[threading.RLock() for _ in range(1024)]

def chat(prompt,model=None,system=None,temperature=0.0,max_tokens=1500,tag="",json_mode=False):
    with _gates[hash(prompt)%len(_gates)]:
        return _chat(prompt,model,system,temperature,max_tokens,tag,json_mode)

def _chat(prompt,model=None,system=None,temperature=0.0,max_tokens=1500,tag="",json_mode=False):
    model=model or NODE_MODEL
    msgs=([{"role":"system","content":system}] if system else [])+[{"role":"user","content":prompt}]
    base_key=hashjson([model,msgs,temperature,max_tokens,tag,json_mode])
    scope=SCOPE.get()
    k=base_key if scope in {"archive","static"} else hashjson([scope,base_key])
    val,status=find(k,scope)
    if val is None:
        if REMOTE is None or scope=="archive":
            raise Missing(f"missing text {model} {max_tokens} {tag} {k}")
        val=REMOTE.generate(k,model,msgs,temperature,max_tokens,json_mode,tag)
        put([(k,val)])
        status="api"
    if scope=="static" and status!="history" and max_tokens==3000 and json_mode:
        try:
            json.loads(val)
        except ValueError:
            if (REMOTE and REMOTE.was_cut(k)) or status=="query":
                kept=recover_extraction(val)
                record={"key":k,"qid":QUESTION.get(),"node":RUN.get(),
                        "entities":len(kept.get("entities",[])),"relations":len(kept.get("relations",[])),
                        "summary":bool(kept.get("summary"))}
                with _meter_lock:
                    folder=WORK/"cache"/"partial_extract"
                    folder.mkdir(exist_ok=True)
                    f=folder/(k+".json")
                    if not f.exists():
                        f.write_text(json.dumps(dict(record,raw=val,retained=kept),ensure_ascii=False),encoding="utf8")
                val=json.dumps(kept,ensure_ascii=False)
    log_event({"key":k,"base":base_key,"type":"text","role":getattr(METER,"role","other"),
               "node":getattr(METER,"node",None),"tag":tag,"temperature":temperature,"max_tokens":max_tokens,
               "json":json_mode,"from":status,"response":val,"input_chars":len(prompt)+len(system or "")})
    _meter(prompt,system,val)
    return val

def vl(image_path,prompt,model=None):
    model=model or VL_MODEL
    digest=hashlib.md5(base64.b64encode(Path(image_path).read_bytes())).hexdigest()
    k=hashlib.sha256(json.dumps([model,prompt,digest]).encode()).hexdigest()
    val,_=find(k,"archive")
    if val is None:
        val=read(HERE/"data"/"image_transcripts.json").get(k)
        if val is None: raise Missing("missing archived image "+k)
    return val

def embed(texts,model=None,dim=1024,batch=10):
    if len(texts)==1:
        with _gates[hash(texts[0])%len(_gates)]:
            return _embed(texts,model,dim,batch)
    return _embed(texts,model,dim,batch)

def _embed(texts,model=None,dim=1024,batch=10):
    model=model or EMB_MODEL
    if not texts:
        return np.zeros((0,dim),dtype=np.float32)
    values={}
    todo={}
    keys=[]
    scope="archive" if SCOPE.get()=="archive" else "static"
    for text in texts:
        text=(text or " ")[:8000]
        k=hashjson([model,dim,text])
        keys.append(k)
        val,src=find(k,scope)
        if val is None:
            todo[k]=text
        else:
            values[k]=np.frombuffer(base64.b64decode(val),dtype=np.float32)
    if todo:
        if REMOTE is None or scope=="archive":
            raise Missing(f"missing vectors {len(todo)} of {len(keys)} first {next(iter(todo))}")
        items=list(todo.items())
        def fill(chunk):
            found=REMOTE.vectorize(model,dim,chunk)
            assert len(found)==len(chunk)
            rows=[]
            for (key,_),arr in zip(chunk,found):
                vec=np.asarray(arr,dtype=np.float32)
                assert vec.shape==(dim,) and np.isfinite(vec).all() and np.linalg.norm(vec)>0
                values[key]=vec
                rows.append((key,base64.b64encode(vec.tobytes()).decode()))
            put(rows)
        pmap(fill,[items[i:i+batch] for i in range(0,len(items),batch)],workers=5)
    log_event({"type":"embed","keys":keys,"requested":len(todo)})
    M=np.stack([values[k] for k in keys])
    return M/(np.linalg.norm(M,axis=1,keepdims=True)+1e-9)

def install():
    os.environ["FAULT"]=""
    sys.modules["llm"]=sys.modules[__name__]
    sys.path.insert(0,str(PUBLIC/"src"))
    import fk16, baselines_orig
    return fk16,baselines_orig

