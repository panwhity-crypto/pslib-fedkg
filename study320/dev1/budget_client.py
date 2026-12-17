"""DashScope Beijing client. Fixed models and URL, persistent pre-debit, no redirects."""
import collections
import hashlib
import json
import os
import re
import sqlite3
import ssl
import threading
import time
from datetime import datetime, timezone

import urllib3
import local_model as model
from paths320 import WORK, hashjson

ORIGIN="https://dashscope.aliyuncs.com/compatible-mode/v1/"
LIMIT=10.0
PHASE_CAP={"connect":0.01,"index":2.0,"development":1.0,"main":9.7,"score":1.6,"checks":0.65}
RATES={"qwen-flash":(0.15,1.50),"text-embedding-v4":(0.50,0.0)}
LEDGER=WORK/"cache"/"charges.sqlite"

class Stop(RuntimeError):
    pass

class Transport(RuntimeError):
    pass

class Client:
    def __init__(self,phase):
        self.phase=phase
        self.ceiling=PHASE_CAP[phase]
        self.limit=min(LIMIT,float(os.environ.get("STUDY320_CAP",LIMIT)))
        self.key=os.environ.pop("DASHSCOPE_API_KEY","").strip()
        if not re.fullmatch(r"sk-[a-zA-Z0-9_.-]{16,260}",self.key):
            raise Stop("The dedicated experiment credential is unavailable")
        self.lock=threading.RLock()
        self.block=threading.Event()
        self.db=sqlite3.connect(LEDGER,timeout=30,check_same_thread=False)
        self.db.execute("pragma journal_mode=WAL")
        self.db.execute("""create table if not exists requests(
            id integer primary key, phase text, started text, qid text, arm text,
            model text, tag text, digest text, attempt integer, reserved real,
            upper_cost real, cost real, input_tokens integer, output_tokens integer,
            status text, finish text, request_id text, duration real, returned text)""")
        self.db.commit()
        self.pool=urllib3.PoolManager(num_pools=1,maxsize=20,block=True,
                                     ssl_context=ssl.create_default_context(),retries=False)
        self.text_slots=threading.BoundedSemaphore(12)
        self.emb_slots=threading.BoundedSemaphore(5)
        self.delays={"qwen-flash":0.0,"text-embedding-v4":0.0}
        self.errors=collections.deque(maxlen=40)

    def was_cut(self,digest):
        with self.lock:
            return self.db.execute("select 1 from requests where digest=? and finish='length' limit 1",(digest,)).fetchone() is not None

    def costs(self):
        with self.lock:
            return self.db.execute("select coalesce(sum(upper_cost),0),coalesce(sum(cost),0),count(*) from requests").fetchone()

    def check(self):
        if self.block.is_set() or (WORK/"cache"/"finish").exists() or (WORK/"cache"/"pause").exists():
            raise Stop("stage paused")

    def reserve(self,name,tag,digest,attempt,bound):
        with self.lock:
            self.check()
            with self.db:
                self.db.execute("begin immediate")
                total=self.costs()[0]
                local=self.db.execute("select coalesce(sum(upper_cost),0) from requests where phase=?",(self.phase,)).fetchone()[0]
                if total+bound>self.limit or local+bound>self.ceiling:
                    self.block.set()
                    raise Stop("spending ceiling")
                row=self.db.execute("""insert into requests
                    (phase,started,qid,arm,model,tag,digest,attempt,reserved,upper_cost,status)
                    values(?,?,?,?,?,?,?,?,?,?,?)""",
                    (self.phase,datetime.now(timezone.utc).isoformat(),model.QUESTION.get(),model.RUN.get(),
                     name,tag,digest,attempt,bound,bound,"pending"))
                return row.lastrowid

    def record(self,i,elapsed,status,finish="",out=None,tokens=None):
        out=out or {}
        rid=re.sub(r"[^0-9A-Za-z_-]","",str(out.get("id") or out.get("request_id") or ""))[:85]
        returned=str(out.get("model") or "")[:45]
        with self.lock,self.db:
            self.db.execute("update requests set status=?, finish=?,request_id=?,duration=?,returned=? where id=?",
                            (status,finish,rid,elapsed,returned,i))
            if tokens is not None:
                it,ot,cost=tokens
                self.db.execute("update requests set input_tokens=?,output_tokens=?,cost=?,upper_cost=? where id=?",
                                (it,ot,cost,cost*1.1+0.000002,i))
            self.errors.append(status!="ok")
            if i%100==0 or status!="ok":
                bound,est,count=self.costs()
                print("request",i,status,"tokens",tokens[:2] if tokens else "unknown",
                      "cumulative",round(est,5),"upper",round(bound,5),flush=True)
            if len(self.errors)>=12 and sum(self.errors)>=6:
                self.block.set()

    def request(self,name,payload,tag,digest):
        is_embedding=name=="text-embedding-v4"
        if name not in RATES or payload["model"]!=name:
            raise Stop("unregistered model")
        url=ORIGIN+("embeddings" if is_embedding else "chat/completions")
        data=json.dumps(payload,ensure_ascii=False).encode()
        # Every UTF-8 byte may consume a token. The fixed margin covers the chat template.
        maxin=len(data)+512
        maxout=payload.get("max_tokens",0)
        if maxin>126000 or maxout>3000:
            raise Stop("tier guard")
        ip,op=RATES[name]
        reserve=(ip*maxin+op*maxout)*1.10/1e6+0.000002
        for attempt in [1,2]:
            self.check()
            with (self.emb_slots if is_embedding else self.text_slots):
                with self.lock:
                    now=time.monotonic()
                    target=max(now,self.delays[name])
                    self.delays[name]=target+(0.070 if is_embedding else 0.103)
                if target>now:
                    time.sleep(target-now)
                i=self.reserve(name,tag,digest,attempt,reserve)
                t0=time.monotonic()
                status="transport"
                try:
                    reply=self.pool.request("POST",url,body=data,
                           headers={"Content-Type":"application/json","Authorization":"Bearer "+self.key},
                           timeout=urllib3.Timeout(connect=12,read=110),redirect=False,retries=False)
                    status=str(reply.status)
                    try:
                        out=json.loads(reply.data)
                    except (ValueError,UnicodeError):
                        out={}
                except (urllib3.exceptions.HTTPError,TimeoutError,OSError) as e:
                    status=type(e).__name__
                    out={}
                elapsed=time.monotonic()-t0
                if status=="200" and isinstance(out,dict) and out.get("usage"):
                    usage=out["usage"]
                    it=int(usage.get("prompt_tokens",usage.get("input_tokens",usage.get("total_tokens",0))))
                    ot=int(usage.get("completion_tokens",0))
                    if it<=0 or it>maxin or ot>maxout or (not is_embedding and "completion_tokens" not in usage):
                        self.record(i,elapsed,"meter_error",out=out)
                        self.block.set()
                        raise Stop("unexpected token accounting")
                    if out.get("model") and out["model"]!=name:
                        self.record(i,elapsed,"model_change",out=out)
                        self.block.set()
                        raise Stop("model identifier changed")
                    cost=(ip*it+op*ot)/1e6
                    finish="" if is_embedding else str((out.get("choices") or [{}])[0].get("finish_reason",""))
                    self.record(i,elapsed,"ok",finish,out,(it,ot,cost))
                    if not is_embedding and finish not in {"stop","length"}:
                        raise Transport(f"invalid response termination {i}")
                    return out
                code=(out.get("error") or {}).get("code","") if isinstance(out.get("error"),dict) else out.get("code","")
                code=str(code)[:50] if re.fullmatch(r"[\w.:-]{1,50}",str(code)) else "unspecified"
                self.record(i,elapsed,status,code)
                if status in {"401","403","402","404","200","SSLError"} or (status=="400" and code not in {"DataInspectionFailed","data_inspection_failed"}):
                    self.block.set()
                    raise Stop(f"network or configuration error HTTP {status}, code {code}")
                retryable=status in {"408","429","500","502","503","504"} or not status.isdigit()
                if not retryable or attempt==2:
                    raise Transport(f"request {i} HTTP {status}, code {code}")
            time.sleep(4 if status=="429" else 2)

    def generate(self,k,name,messages,temperature,max_tokens,json_mode,tag):
        if name!="qwen-flash":
            raise Stop("unexpected chat model")
        payload=dict(model=name,messages=messages,temperature=temperature,max_tokens=max_tokens,
                     enable_thinking=False,stream=False)
        if json_mode:
            payload["response_format"]={"type":"json_object"}
        out=self.request(name,payload,tag or "chat",k)
        return out["choices"][0]["message"]["content"] or ""

    def vectorize(self,name,dim,chunk):
        if name!="text-embedding-v4" or dim!=1024 or not 1<=len(chunk)<=10:
            raise Stop("unexpected embedding configuration")
        msg=dict(model=name,input=[t for _,t in chunk],dimensions=dim,encoding_format="float")
        out=self.request(name,msg,"embed",hashjson([k for k,_ in chunk]))
        rows=sorted(out["data"],key=lambda x:x["index"])
        assert [r["index"] for r in rows]==list(range(len(chunk)))
        return [r["embedding"] for r in rows]
