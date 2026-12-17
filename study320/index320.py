"""Indexing entry point. Cached static computations are keyed by complete inputs and model version."""
from paths320 import *
import sys,pickle
import numpy as np
import local_model as llm
from budget_client import Client,Stop

NIDS=['N1','N2','N3','N4','N5']

def verify():
    for name,digest in read(DATA/'manifest.json').items():
        if sha(DATA/name)!=digest:raise ValueError('Frozen task changed: '+name)
    return hashjson([sha(DATA/'docs.json'),sha(HERE/'data/image_transcripts.json'),llm.NODE_MODEL,
              llm.EMB_MODEL,llm.SUM_MODEL,1024,1200,hashlib.sha256((PUBLIC/'src/fedkg.py').read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')).hexdigest()])

def load_nodes(build=False,central=True):
    root=CACHE/'index'/verify()
    root.mkdir(exist_ok=True,parents=True)
    fk,_=llm.install()
    llm.SCOPE.set("static")
    llm.QUESTION.set("index")
    docs=read(DATA/'docs.json')
    docs['ALL']=[d for n in NIDS for d in docs[n]]
    rows=[]
    def one(n):
        llm.RUN.set(n)
        target=root/(n+'.pkl')
        if target.exists():
            with target.open('rb')as f:node=pickle.load(f)
        elif build:
            print('Indexing',n,len(docs[n]),flush=True)
            node=fk.NodeIndex(n,docs[n],str(BASE),lang='zh',chunk_size=1200,image_mode='fusion').build(workers=8)
            fk.prep_runtime(node)
            tmp=target.with_suffix('.partial')
            with tmp.open('wb')as f:pickle.dump(node,f,protocol=5)
            tmp.replace(target)
        else:raise FileNotFoundError(target)
        if node.docs!=docs[n] or node.E.shape!=(len(node.nodes),1024) or node.C.shape!=(len(node.chunks),1024):
            raise ValueError('Invalid index '+n)
        fk.add_doc_hub_edges(node,'zh')
        values=dict(node=n,docs=len(node.docs),chunks=len(node.chunks),entities=len(node.nodes),images=len(node.images),
                blank_summaries=sum(not str(c.get("summary_ex","")).strip() for c in node.chunks),
                sha256=sha(target))
        rows.append(values)
        if build: print(n,values['chunks'],values['blank_summaries'],llm.REMOTE.costs() if llm.REMOTE else 'cached',flush=True)
        return node
    nodes={n:one(n)for n in (NIDS+['ALL'] if central else NIDS)}
    if build:table(TABLE/'馆藏索引.csv',rows)
    return nodes

if __name__=='__main__':
    init()
    if '--live' in sys.argv:
        assert read(WORK/'接口核验.json')['structured_response']
        llm.REMOTE=Client('index')
    try:
        load_nodes(True)
        print('Ready',verify())
    finally:
        print('Static cache:',llm.COUNTS)
        if llm.REMOTE:print('Cumulative:',llm.REMOTE.costs())
