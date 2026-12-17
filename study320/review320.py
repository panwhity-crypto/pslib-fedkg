"""Build a self-contained, local, read-only evidence viewer; no network requests."""
from paths320 import *
from collections import defaultdict,Counter
import re

NAMES={'ours':'本文方法','ans1':'一次下发，回传答复','ev':'按结构回传证据','ev1':'一次下发，回传证据',
    'fedrag_al':'FedRAG 对齐设置','central':'集中建库','nostep':'去分步下发','nopar':'去对象拆分',
    'noverify':'去答案校验','noconf':'去置信度','single':'固定单馆 N3','noid':'去标识符加权',
    'nogateconf':'去前置拒答及置信度','nogate':'去前置拒答','fedrag':'FedRAG 原设置',
    'ragroute_al':'RAGRoute 对齐设置','ragroute':'RAGRoute 原设置'}
DOMAINS=dict(test='主实验',holdout='新案例',control='普通题',repeat='原题再答',rewrite='等义改写')
def fragment(body,value):
    if not value or value not in body:return body
    i=body.index(value)
    a=max(0,i-55);b=min(len(body),i+len(value)+55)
    return ('…' if a else '')+body[a:b]+('…' if b<len(body)else '')
def data():
    from results320 import cohort,fileof
    docs={d['doc_id']:d for v in read(DATA/'docs.json').values()for d in v}
    vs={x['qid']:x for x in rows(TABLE/'附图转写核验.csv')}
    exposures={x['qid']:x for x in rows(TABLE/'原文重合_ours.csv')}
    records=[]
    for split in DOMAINS:
        if not (TABLE/(split+'_逐题.csv')).is_file():continue
        z=defaultdict(dict)
        for line in rows(TABLE/(split+'_逐题.csv')):
            z[line['qid']][line['method']]=line
        path=TABLE/(split+'_溯源.csv')
        trace=defaultdict(list)
        for x in rows(path)if path.is_file() else []:
            x['fragment']=fragment(docs[x['doc']]['text'],x['value'])
            trace[x['qid']].append(x)
        for q in cohort(split):
            i=q['qid'];answers=[]
            for method,r in z[i].items():
                j=read(fileof(split,i,method,True))
                answers.append(dict(m=method,f=float(r['fac_f1']),p=float(r['precision']),r=float(r['recall']),
                    s=r['strict'],u=int(r['upload']),c=int(r['text_calls']),a=r['answer'],b=r['review'],
                    pc=j['pred'],pv=j['p'],gc=j['gold'],gv=j['r']))
            x=read(fileof(split,i,'ours'));tr=x['trace']
            steps=[dict(q=a['q'],a=a['answer'],c=[[c['node'],int(bool(c.get('gated'))),
                 round(c.get('conf',0),2),c['answer']]for c in a['cands']])for a in tr.get('steps',[])]
            sources=[]
            if not trace[i]:
                for did in q.get('evidence_docs',[]):
                    d=docs[did];sources.append([did,d['title'],d['text']])
            if i in vs:sources.append([vs[i]['doc'],'附图转写 · '+vs[i]['image'],vs[i]['vl_transcript']])
            records.append(dict(id=i,sp=split,cat=q['category'],q=q['question'],g=q['answer'],a=answers,
                source=sources,trace=trace[i],steps=steps,flags=tr.get('flags',[]),
                tag=q.get('cluster',''),overlap=exposures.get(i)if split=='test'else None))
    return dict(names=NAMES,domains=DOMAINS,records=records)
def build(payload):
    template=(HERE/'viewer.html').read_text(encoding='utf8')
    encoded=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    assert template.count('##DATA##')==1
    page=template.replace('##DATA##',encoded)
    out=WORK/'逐题核查.html'
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(page,encoding='utf8')
    print('Evidence viewer',len(payload['records']),out.stat().st_size)
if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--archive']:build(read(HERE/'reference'/'review.json.gz'))
    else:build(data())
