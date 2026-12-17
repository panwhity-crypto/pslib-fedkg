"""One low-cost functional probe, explicitly opt in. No external connection by default."""
from paths320 import *
import sys
import numpy as np
import local_model as model
from budget_client import Client, Stop

def main():
    init()
    path=WORK/'接口核验.json'
    if path.exists():
        print(read(path))
        return
    if sys.argv[1:] != ['--live']:
        print('Offline. Use --live for the authorised connectivity check.')
        return
    fk,_=model.install()
    sample=read(BASE/'N5'/'docs.json')[0]
    text=sample['title']+'\n'+fk.fedkg.chunk_doc(sample,1200)[0]
    prior=model.embed([text])[0] if model.ARCHIVES else None
    model.QUESTION.set("connect")
    model.RUN.set("probe")
    model.SCOPE.set("probe320")
    client=Client('connect')
    model.REMOTE=client
    try:
        k=hashjson([model.EMB_MODEL,1024,text])
        vec=np.array(client.vectorize(model.EMB_MODEL,1024,[(k,text)])[0])
        sim=float(np.dot(prior,vec)/np.linalg.norm(vec)) if prior is not None else None
        if len(vec)!=1024 or (sim is not None and not sim>=0.999): raise Stop('embedding mismatch')
        ans=model.chat('馆藏记录的开馆日为周三。返回 JSON，字段 day，保留原文。',json_mode=True,max_tokens=48)
        if model.parse_json(ans,{}).get('day') not in ('周三','星期三'):raise Stop('chat schema')
        obj=dict(model=model.NODE_MODEL,embedding=model.EMB_MODEL,sim=sim,dimensions=len(vec),structured_response=True)
        print(obj)
        write(path,obj)
    finally:print('capped, estimated, requests:',client.costs())

if __name__=='__main__':main()
