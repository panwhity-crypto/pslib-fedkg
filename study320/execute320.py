"""Operational runner: python study320/execute320.py --help. Default is offline."""
import os,sys,time,datetime,threading,itertools,argparse,pickle,random
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
from paths320 import *
from index320 import load_nodes,verify,NIDS
import local_model as model
from budget_client import Client,Stop,Transport
from field320 import result
from design320 import K
import numpy as np

MAIN=['ours','ans1','ev','ev1','fedrag_al','central']
ABLATIONS={'ans1':dict(step=False,par=False),'ev':dict(agg='evidence'),
 'ev1':dict(agg='evidence',step=False,par=False),'nostep':dict(step=False),'nopar':dict(par=False),
 'nogate':dict(gate=False),'noid':dict(idmatch=False),'noconf':dict(conf=False,keep_verify=True),
 'noverify':dict(verify=False),'nogateconf':dict(gate=False,conf=False,keep_verify=True)}
BASELINES=['fedrag_al','fedrag','ragroute','ragroute_al']
OPTIONAL=['nostep','nopar','noverify','noconf','single','noid','nogateconf','nogate','fedrag','ragroute_al','ragroute']
ALL=MAIN+OPTIONAL
IDENTITY=['dev1','dev2','validation','test','holdout','control','repeat','rewrite']
RECORDS=CACHE/'records'
LOCKFILE=WORK/'冻结记录.json'
mutex=threading.Lock()

def fingerprint():
    paths=([HERE/p for p in ('method320.py','design320.py','field320.py','fac320.py','execute320.py','budget_client.py','local_model.py','index320.py','paths320.py')]
           + [PUBLIC/'src'/p for p in ('baselines_orig.py','fk16.py','fedkg.py')] + [PUBLIC/'supplement/fk16_r11.py',HERE/'PROTOCOL.md'])
    token=verify()
    indexes={k:sha(CACHE/'index'/token/(k+'.pkl')) for k in NIDS+['ALL']}
    return dict(inputs=token,indexes=indexes,manifest=sha(DATA/'manifest.json'),programs={p.relative_to(PUBLIC).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()for p in paths})

def freeze():
    if LOCKFILE.exists():
        if read(LOCKFILE)['fingerprint']!=fingerprint():raise ValueError('frozen configuration mismatch')
        print('Already frozen')
        return
    if not (TABLE/'样本与评分核验.json').exists():raise RuntimeError('Run offline320.py before freezing')
    for split in ('dev1','dev2','validation'):
        for x in cohort(split):
            for arm in (['ours'] if split=='validation' else ['ours','ans1','ev']):
                if not fileof(split,x['qid'],arm,True).exists():raise ValueError('Development phase incomplete')
    write(LOCKFILE,dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),fingerprint=fingerprint(),
        seed=121747,methods=ALL,scoring='fac320 and field320 strict',cap=10))
    print(sha(LOCKFILE))

def group(split):
    return 'dev' if split.startswith('dev') else 'test' if split in ('rewrite','repeat') else split

def cohort(split):
    q=read(DATA/(group(split)+'.json'))
    if split in ['repeat','rewrite']:
        rng=random.Random(121747)
        q=list(itertools.chain.from_iterable(rng.sample([e for e in q if e['category']==typ],8)for typ in K[5:]))
        if split=='rewrite':
            for e in q:
                e['question']=e['paraphrase']+('每个姓名前请保留对应的完整案号。' if e['category']=='双对象' else '')
    return q

def fileof(split,qid,arm,score=False):
    return RECORDS/split/qid/(arm+('.judge' if score else '')+'.json.gz')

def router(nodes,bo):
    x=read(DATA/'router.json')
    assert len(x)==272
    # Keep a query and its descriptive paraphrase in the same partition.
    families={}
    for t in x:families.setdefault(t['qid'],[]).append(t['question'])
    ids=sorted(families)
    rng=random.Random(42)
    rng.shuffle(ids)
    train=[];val=[]
    for i in ids:
        (val if len(val)+len(families[i])<=55 else train).extend(families[i])
    assert len(val)==55 and len(train)==217
    lib={k:nodes[k] for k in NIDS}
    model.SCOPE.set('static');model.QUESTION.set('router');model.RUN.set('train')
    path=CACHE/('router-'+hashjson([verify(),train,val])+'.pkl')
    R=bo.build_router(lib,train,val,str(path))
    write(TABLE/'路由训练划分.json',dict(train=train,validation=val,val_acc=float(R['val_acc'])))
    return R

def inst(arms,nodes):
    fk,bo=model.install()
    import method320
    fk.toks('联合咨询','zh')
    for n in nodes.values():fk.bm25(n,'zh')
    lib=method320.build()
    cen=method320.build(True)
    r=router(nodes,bo)if any(a.startswith('ragroute')for a in arms) else None
    return lib,cen,bo,r

def infer(query,arm,modules,nodes):
    lib,cen,bo,r=modules
    sel=['ALL']if arm=='central' else ['N3']if arm=='single' else NIDS
    books={n:nodes[n]for n in sel}
    if arm=='fedrag_al':return bo.fedrag_aligned(query,books,'zh')
    if arm=='fedrag':return bo.fedrag_orig(query,books,'zh')
    if arm=='ragroute':return bo.ragroute(query,books,'zh',r)
    if arm=='ragroute_al':return bo.ragroute_aligned(query,books,'zh',r)
    method=cen if arm=='central' else lib
    enc=method.QueryEncoder(mode='mia',delta=method.CFG['delta'])
    return method.federated(query,books,enc,'zh',dict(ABLATIONS.get(arm,{})))

def evaluate(q,ans,metric):
    # Preserve the four original Fac-F1 calls and record the individual verdicts.
    if not ans:return dict(fac_f1=0.,precision=0.,recall=0.,pred=[],gold=[],p=[],r=[])
    pred=metric._decompose(ans,model.EVAL_MODEL,q['question'])
    gold=metric._decompose(q['answer'],model.EVAL_MODEL,q['question'])
    if pred and gold:
        prem='问题：'+q['question']+'\n标准答案：'+q['answer']
        p=metric._verify(pred,prem,model.EVAL_MODEL)
        r=metric._verify(gold,ans,model.EVAL_MODEL)
    else:p=r=[]
    P=sum(p)/len(pred)if pred else 0.
    R=sum(r)/len(gold)if gold else 0.
    return dict(fac_f1=2*P*R/(P+R)if P+R else 0.,precision=P,recall=R,pred=pred,gold=gold,p=p,r=r)

def one(split,qid,query,arm,scope,modules,nodes,digest):
    path=fileof(split,qid,arm)
    if path.exists():
        x=read(path)
        assert x['question']==query and x['version']==digest
        return x
    model.SCOPE.set(scope);model.QUESTION.set(qid);model.RUN.set(split+'/'+arm)
    events=[]
    model.ACTIVE_LOG.set(events)
    start=time.monotonic()
    try:
        answer,tr=infer(query,arm,modules,nodes)
        issue=''
    except Transport as ex:
        issue=str(ex);answer='';tr=dict(upload=[],dispatch=[],flags=['technical failure'],steps=[],calls={})
    finally:model.ACTIVE_LOG.set(None)
    data=dict(split=split,qid=qid,method=arm,version=digest,question=query,answer=answer,trace=tr,
              failure=issue,seconds=time.monotonic()-start,events=events)
    write(path,data)
    return data

def judge(split,q,arm,metric):
    qid=q['qid']
    source=fileof(split,qid,arm)
    path=fileof(split,qid,arm,True)
    if not source.exists():return None
    x=read(source)
    assert x['question']==q['question']
    key=hashjson([x['question'],x['answer'],q['answer']])
    if path.exists():
        j=read(path)
        assert j['key']==key
        return j
    model.SCOPE.set('score320');model.QUESTION.set(qid);model.RUN.set('score/'+split+'/'+arm)
    events=[];model.ACTIVE_LOG.set(events)
    try:
        rec=evaluate(q,x['answer'],metric)
        issue=''
    except Transport as ex:
        issue=str(ex)
        rec=evaluate(q,'',metric)
    finally:model.ACTIVE_LOG.set(None)
    data=dict(**rec,issue=issue,events=events,key=key)
    write(path,data)
    return data

def run(split,arms,live,action,workers,limit=None):
    init()
    if not arms or not set(arms)<=set(ALL) or len(arms)!=len(set(arms)):raise ValueError(arms)
    dev=split in ('dev1','dev2','validation')
    if dev and LOCKFILE.exists() and live:raise Stop('Development is closed')
    if not dev and live and (not LOCKFILE.exists() or read(LOCKFILE)['fingerprint']!=fingerprint()):
        raise Stop('Freeze and check the implementation before testing')
    if not dev and limit:raise ValueError('No item targeting in the formal round')
    if live and not read(WORK/'接口核验.json')['structured_response']:raise Stop('missing probe')
    questions=cohort(split)
    if limit:questions=questions[:limit]
    gen=action in ('both','predict')
    scoring=action in ('both','score')
    phase='development'if dev else 'score'if not gen else 'checks' if split not in ('test','control') else 'main'
    if live:model.REMOTE=Client(phase)
    model.install()
    import fac320
    nodes=load_nodes(central='central'in arms)if gen else None
    modules=inst(arms,nodes)if gen else None
    version=hashjson(fingerprint())
    count=Counter();sums=Counter();errors=Counter()
    print('RUN',split,action,len(questions),arms,'version',version,flush=True)
    def job(q):
        qid=q['qid']
        scope=('development-shared'if split.startswith('dev')else split)+'/'+qid
        out=[]
        for arm in arms:
            if live:model.REMOTE.check()
            x=one(split,qid,q['question'],arm,scope,modules,nodes,version)if gen else None
            j=judge(split,q,arm,fac320)if scoring else None
            out.append((arm,bool((x or {}).get('failure') or (j or {}).get('issue')),j))
        return out
    # Each worker handles all methods for one question, enabling identical request reuse.
    # Scheduling never reads labels, output scores or answers.
    random.Random(121747).shuffle(questions)
    with ThreadPoolExecutor(max_workers=workers)as pool:
        futures={pool.submit(job,q):q['qid'] for q in questions}
        try:
            for i,ft in enumerate(as_completed(futures),1):
                for arm,err,j in ft.result():
                    count[arm]+=1;errors[arm]+=int(err)
                    if j:sums[arm]+=j['fac_f1']
                if i%10==0 or i==len(questions):
                    print(split,i,'questions',sum(errors.values()),'errors',model.REMOTE.costs() if live else 'offline',flush=True)
        except BaseException:
            for ft in futures:ft.cancel()
            if live:model.REMOTE.block.set()
            raise
    if dev and scoring:print('Development averages',[(a,round(sums[a]/count[a],4))for a in arms])
    print('COMPLETE',count,'failures',errors,flush=True)

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('split',choices=IDENTITY+['freeze','plan'])
    arg.add_argument('--live',action='store_true')
    arg.add_argument('--arms',nargs='+',choices=ALL,default=['ours'])
    arg.add_argument('--workers',type=int,default=7)
    arg.add_argument('--action',choices=['predict','score','both'],default='both')
    opt=arg.parse_args()
    if opt.split=='freeze':freeze()
    elif opt.split=='plan':
        for phase in IDENTITY:print(phase,len(cohort(phase)))
    else:run(opt.split,opt.arms,opt.live,opt.action,opt.workers)
