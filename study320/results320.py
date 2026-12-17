"""Collect frozen per-question answers and score records. No API access."""
from pathlib import Path
import datetime,sys,sqlite3,json,argparse,itertools
from collections import defaultdict,Counter
import numpy as np
from paths320 import *
from execute320 import fileof,cohort,ALL,IDENTITY,RECORDS,LOCKFILE
from field320 import result,norm,present
from design320 import K
G=20
def costrows():
    # No credential, secret, or provider request identifier is exported.
    db=sqlite3.connect((CACHE/'charges.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    try:
        return [dict(r) for r in db.execute("select id,phase,started,qid,arm,model,tag,digest,attempt,upper_cost,cost,input_tokens,output_tokens,status,finish,duration from requests order by id")]
    finally:db.close()
def ledger():
    events=costrows()
    table(TABLE/'调用计量.csv',events)
    grouped=defaultdict(list)
    for x in events:grouped[x['phase'],x['arm'],x['model']].append(x)
    report=[]
    for (phase,arm,kind),z in grouped.items():
        def total(k):return sum(x[k] or 0 for x in z)
        report.append(dict(phase=phase,run=arm,model=kind,requests=len(z),ok=sum(x['status']=='ok'for x in z),
            cut=sum(x['finish']=='length'for x in z),prompt=total('input_tokens'),completion=total('output_tokens'),
            cost=total('cost'),upper=total('upper_cost')))
    table(TABLE/'分组成本.csv',report)
    out=dict(success=sum(x['status']=='ok' for x in events),total=len(events),cut=sum(x['finish']=='length'for x in events),
             estimated=sum(x['cost']or 0 for x in events),upper=sum(x['upper_cost']for x in events))
    write(TABLE/'计费估算.json',out)
    return out
def visible_upload(s):
    return str(s['answer'])if 'answer'in s else s.get('ctx','')
def metric_detail(x,q,j,prices):
    arm=x['method'];tr=x['trace'];answer=x['answer']
    texts=[e for e in x['events'] if e['type']=='text']
    embs=[e for e in x['events'] if e['type']=='embed']
    prices_text=[prices.get(e['key']) for e in texts]
    prices_emb=[prices.get(hashjson(e['keys'])) for e in embs]
    costs=[p for p in prices_text+prices_emb if p]
    sc=result(q,answer)
    ctx=[(e['node'],e.get('ctx','')) for st in tr.get('steps',[])for e in st.get('cands',[])]
    cands=[e for st in tr.get('steps',[])for e in st.get('cands',[])]
    u=tr.get('upload',[])
    d=tr.get('dispatch',[])
    # Internal communication in one index is not cross-site traffic.
    inter=arm not in ('central','single')
    def size(part,byt=False):
        return sum(len(t.encode('utf8'))if byt else len(t) for n,t in part)
    ux,dx=(size(u),size(d)) if inter else (0,0)
    ub,db=(size(u,True),size(d,True)) if inter else (0,0)
    flags=tr.get('flags',[])
    row=dict(split=x['split'],qid=q['qid'],method=arm,category=q['category'],cluster=q.get('cluster',q['qid']),
             question=x['question'],gold=q['answer'],answer=answer,fac_f1=(j or {}).get('fac_f1'),
             precision=(j or {}).get('precision'),recall=(j or {}).get('recall'),
             strict=sc.get('strict'),ordinary=sc.get('complete'),hits=sc.get('hits'),n_fields=sc.get('n_fields'),
             binding=sc.get('binding',''),review='|'.join(sc.get('reasons',[])+sc.get('flags',[])),
             failure=x['failure'],judge_failure=(j or {}).get('issue',''),
             empty_pred_claim=int(bool(j and answer and not j['pred'])),empty_gold_claim=int(bool(j and answer and not j['gold'])),
             upload=ux,dispatch=dx,up_bytes=ub,down_bytes=db,total_bytes=ub+db,internal_upload=size(u),
             ctx_chars=sum(len(t)for _,t in ctx) if ctx else tr.get('center_ctx_chars',0),
             text_calls=len(texts),node_calls=sum(e['role']=='node'for e in texts),embed_inputs=sum(len(e['keys'])for e in embs),
             input_chars=sum(e.get('input_chars',0)for e in texts),output_chars=sum(len(e.get('response',''))for e in texts),
             fresh_text=sum(e['from']=='api'for e in texts),
             text_cost=sum(p['cost']for p in prices_text if p),unknown_text=sum(p is None for p in prices_text),
             embed_cost_known=sum(p['cost'] for p in prices_emb if p),unknown_emb=sum(p is None for p in prices_emb),
             cut=sum(p['finish']=='length'for p in costs),step=int(any(len(t)>1 for t in tr.get('plans',[]))),
             parallel=int(len(tr.get('parallel',[]))>=2),lookups=len(d),gated=len(tr.get('gated',[])),
             node_replies=sum('answer'in c and not c.get('gated') for c in cands),stages=len(tr.get('steps',[])),
             judge=tr.get('judge_called',0),verify_calls=sum(e.get('json')and e['max_tokens']==50 and not e['tag'] for e in texts),
             retry=sum(e['tag']=='retry'and e['temperature']==.3 for e in texts),
             flags='|'.join(sorted(flags)),elapsed=x['seconds'],context_digest=hashjson(ctx),query_digest=hashjson(d),
             answer_digest=hashjson(answer),version=x['version'])
    return row

def flow(x,q):
    tr=x['trace']
    raw=norm(x['answer'])
    rows=[]
    for field in q.get('fields',[]):
        owner=field['node']
        src=[(i+1,c) for i,step in enumerate(tr.get('steps',[]))for c in step.get('cands',[]) if c['node']==owner]
        reached=[(i,c) for i,c in src if not c.get('gated')]
        evidence=[(i,c) for i,c in reached if present(field,norm(c.get('ctx','')))]
        replies=[(i,c) for i,c in evidence if present(field,norm(c.get('answer','')))]
        used=[(i,c) for i,c in replies if round(float(c['conf']),2)>=.30]
        in_answer=present(field,raw)
        # "Traceable" means the value occurs along the entire chain. It does not certify attribution or reviewer speed.
        chain=bool(used and in_answer)
        reason='可核对'if chain else '未在来源馆上下文检得' if not evidence else '来源馆未回传' if not replies else '候选未入选'if not used else '终答未保留'
        rows.append(dict(qid=x['qid'],category=q['category'],field=field['label'],value=field['value'],owner=owner,
                     doc=field['doc'],retrieved=int(bool(evidence)),uploaded=int(bool(replies)),eligible=int(bool(used)),
                     in_answer=int(in_answer),linked=int(chain),gap=reason,steps='|'.join(str(i)for i,_ in used),
                     source_answer=' | '.join(c['answer']for _,c in replies)))
    return rows
def summarize(split,arms=ALL,complete=True):
    prices={e['digest']:e for e in costrows()if e['status']=='ok'}
    qs=cohort(split)
    all_rows=[];sources=[];seen=[]
    for arm in arms:
        gen=sum(fileof(split,q['qid'],arm).exists()for q in qs)
        judged=sum(fileof(split,q['qid'],arm,True).exists()for q in qs)
        if not gen:continue
        seen.append(dict(split=split,method=arm,required=len(qs),generated=gen,judged=judged,complete=int(gen==judged==len(qs))))
        if complete and (gen!=len(qs) or judged!=len(qs)):continue
        for q in qs:
            p=fileof(split,q['qid'],arm)
            if not p.exists():continue
            x=read(p)
            assert x['question']==q['question']and x['method']==arm
            jf=fileof(split,q['qid'],arm,True)
            j=read(jf)if jf.exists()else None
            if j:assert j['key']==hashjson([q['question'],x['answer'],q['answer']])
            all_rows.append(metric_detail(x,q,j,prices))
            if arm=='ours':sources.extend(flow(x,q))
    if seen:table(TABLE/(split+'_覆盖.csv'),seen)
    if all_rows:table(TABLE/(split+'_逐题.csv'),all_rows)
    if sources:table(TABLE/(split+'_溯源.csv'),sources)
    return all_rows
def groups(z):
    by=defaultdict(list)
    for x in z:
        labels=[x['category'],'全体']
        if x['category'] in K[5:]:labels+=['跨馆120' if x['split']=='test' else '跨馆']
        if x['category'] in K[:5]:labels+=['常规200' if x['split']=='test' else '常规']
        for key in labels:by[x['method'],key].append(x)
    return by
def agg(z):
    report=[]
    for (arm,cat),arr in groups(z).items():
        def avg(k):
            a=[x[k]for x in arr if x[k]!=None]
            return sum(a)/len(a) if len(a)==len(arr) else None
        def total(k):return sum(x[k] for x in arr)if all(x[k]!=None for x in arr)else None
        rec=dict(method=arm,subgroup=cat,n=len(arr),fac_f1=avg('fac_f1'),strict_sum=total('strict'),strict=avg('strict'),
             ordinary_sum=total('ordinary'),ordinary=avg('ordinary'),precision=avg('precision'),recall=avg('recall'),
             **{k:avg(k)for k in ['upload','up_bytes','total_bytes','dispatch','text_calls','input_chars','output_chars','embed_inputs','text_cost','embed_cost_known','node_replies']},
             **{k:total(k)for k in ['unknown_text','unknown_emb','cut','step','parallel','verify_calls','retry','empty_pred_claim','empty_gold_claim']},
             inference_failure=sum(bool(x['failure'])for x in arr),judge_failure=sum(bool(x['judge_failure'])for x in arr))
        report.append(rec)
    return report
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split',nargs='*')
    a=parser.parse_args()
    for split in a.split:
        assert split in IDENTITY
        z=summarize(split)
        if z:
            res=agg(z)
            table(TABLE/(split+'_汇总.csv'),res)
            for x in res:
                if x['subgroup'] in ('全体','常规200','跨馆120') or split.startswith('dev'):
                    print(x['method'],x['subgroup'],x['n'],round(x['fac_f1'],4),x['strict_sum'],round(x['upload']),round(x['text_calls'],1))
    print(ledger())
