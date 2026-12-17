"""Read-only diagnostics for frozen results; the evaluator never imports this module.
All summaries are produced from aligned qids. No ranking or sample selection takes place.
"""
from paths320 import *
from results320 import costrows, fileof, cohort, K, ALL
from execute320 import LOCKFILE, fingerprint
from collections import Counter,defaultdict
import math,statistics,datetime,re

def mean(a):return statistics.fmean(list(a))
def group(xs,key):
    z=defaultdict(list)
    for x in xs:z[x[key]].append(x)
    return z
def pooled(sp):
    z=rows(TABLE/(sp+'_逐题.csv'))
    qs=cohort(sp)
    byid={q['qid']:q for q in qs}
    out={}
    for m,ls in group(z,'method').items():
        assert len(ls)==len(qs)
        items={x['qid']:x for x in ls}
        assert items.keys()==byid.keys()
        out[m]=items
    return byid,out
def activity(arms):
    rows_=[];paired=[];secondary=[]
    a=arms['ours']
    for label,b in arms.items():
        for g,ids in [('全体',list(a)),('常规200',[i for i in a if a[i]['strict']=='']),('跨馆120',[i for i in a if a[i]['strict']!=''])]+[(t,[i for i in a if a[i]['category']==t]) for t in K]:
            z=[b[i]for i in ids]
            def pos(k):return sum(int(x[k])>0 for x in z)
            def add(k):return sum(int(x[k])for x in z)
            def avg(k):return mean(float(x[k])for x in z)
            rows_.append(dict(method=label,group=g,n=len(z),fac_f1=avg('fac_f1'),strict=sum(int(x['strict'])for x in z) if all(x['strict']!='' for x in z)else '',
                step=pos('step'),parallel=pos('parallel'),verify_q=pos('verify_calls'),verify_n=add('verify_calls'),retry_q=pos('retry'),
                flagged=sum('人工研判' in x['flags']for x in z),fallback=sum('回退' in x['flags']for x in z),
                gate_n=add('gated'),dispatch_n=add('lookups'),node_reply_n=add('node_replies'),calls=avg('text_calls'),
                text_price=avg('text_cost'),same_answer=sum(a[i]['answer']==b[i]['answer']for i in ids),
                same_dispatch=sum(a[i]['query_digest']==b[i]['query_digest']for i in ids),
                same_ctx=sum(a[i]['context_digest']==b[i]['context_digest']for i in ids)))
        if label=='ours':continue
        delta={i:float(a[i]['fac_f1'])-float(x['fac_f1'])for i,x in b.items()}
        for category in K:
            keys=[i for i in a if a[i]['category']==category]
            v=sum(delta[i]for i in keys)
            paired.append(dict(comparator=label,category=category,n=len(keys),net=v,mean=v/len(keys),
               positive=sum(delta[i]>1e-10 for i in keys),negative=sum(delta[i]<-1e-10 for i in keys),
               share=v/sum(delta.values()) if abs(sum(delta.values()))>1e-9 else ''))
        if label in ['noverify','noconf','noid','nostep','nopar','ans1','ev','fedrag_al']:
            for i in a:
                x,y=a[i],b[i]
                secondary.append(dict(qid=i,category=x['category'],method=label,full=x['fac_f1'],other=y['fac_f1'],delta=delta[i],
                        strict_full=x['strict'],strict_other=y['strict'],full_flag=x['flags'],calls_full=x['text_calls'],calls_other=y['text_calls'],
                        question=x['question'],gold=x['gold'],answer_full=x['answer'],answer_other=y['answer']))
    table(TABLE/'模块触发与调用.csv',rows_)
    table(TABLE/'分题型净增益.csv',paired)
    table(TABLE/'配对差逐题.csv',secondary)

def checkrecords():
    f=read(LOCKFILE)
    assert f['fingerprint']==fingerprint()
    version=hashjson(f['fingerprint'])
    costs=costrows()
    prices={e['digest']:e for e in costs if e['status']=='ok'}
    groups=[];exceptions=[];event_seen=set()
    for sp in ['test','holdout','control','rewrite','repeat','dev1','dev2','validation']:
        if not (TABLE/(sp+'_逐题.csv')).exists():continue
        qs,arms=pooled(sp)
        if sp=='test':
            assert len(qs)==320 and len(set(q['cluster']for q in qs.values()))==185
            activity(arms)
        digest=version if sp not in ['dev1','dev2'] else hashjson(read(WORK/('开发一版本.json' if sp=='dev1'else '开发二版本.json')))
        judge_credits={};goldmap={}
        for m,items in arms.items():
            bad=Counter();cut=set();err=set();scores=[];zero=[];physical=0
            for i,q in qs.items():
                a=items[i]
                x=read(fileof(sp,i,m))
                j=read(fileof(sp,i,m,True))
                assert x['version']==a['version']==digest and q['answer']==a['gold'] and x['answer']==a['answer']
                assert x['question']==a['question']==q['question']
                assert j['key']==hashjson([x['question'],x['answer'],q['answer']])
                assert a['answer_digest']==hashjson(a['answer'])
                assert len(j['pred'])<=15 and len(j['gold'])<=15
                if j['pred'] and j['gold']:
                    assert len(j['p'])==len(j['pred']) and len(j['r'])==len(j['gold'])
                    p=sum(j['p'])/len(j['p']);r=sum(j['r'])/len(j['r'])
                    score=2*p*r/(p+r) if p+r else 0.
                else:score=0.
                assert abs(score-float(a['fac_f1']))<1e-10
                if x['answer'] and not j['issue']:
                    assert goldmap.setdefault(i,j['gold'])==j['gold']
                    assert judge_credits.setdefault(j['key'],score)==score
                scores.append(score)
                issue=[]
                if x['failure'] or j['issue']:issue.append('技术失败');err.add(i)
                if not j['pred'] and x['answer']:issue.append('未拆出预测陈述')
                if not j['gold'] and x['answer']:issue.append('未拆出标准陈述')
                if len(j['pred'])==15:issue.append('达到15条拆解上限')
                for stage,record in [('推理',x),('评分',j)]:
                    for event in record['events']:
                        if event['type']!='text':continue
                        info=prices[event['key']]
                        if event['from']=='api':
                            physical+=1
                            assert event['key']not in event_seen
                            event_seen.add(event['key'])
                        if info['finish']=='length':
                            cut.add(i);issue.append(stage+'达到输出上限')
                        if event['json']:
                            try:json.loads(event['response'])
                            except (json.JSONDecodeError,TypeError):issue.append(stage+'JSON非标准')
                if issue:
                    bad.update(set(issue))
                    exceptions.append(dict(split=sp,method=m,qid=i,category=q['category'],issues='|'.join(sorted(set(issue))),fac_f1=score,
                                question=q['question'],answer=x['answer'],gold=q['answer']))
                zero.append(0. if (i in cut or i in err)else score)
            groups.append(dict(split=sp,method=m,n=len(qs),version=digest,cut_questions=len(cut),technical=len(err),
               empty_pred=bad['未拆出预测陈述'],empty_gold=bad['未拆出标准陈述'],claim_cap=bad['达到15条拆解上限'],
               gen_bad_json=bad['推理JSON非标准'],score_bad_json=bad['评分JSON非标准'],fac_f1=mean(scores),
               zero_all_cut=mean(zero),new_text_including_judge=physical))
    table(TABLE/'完整性与截断.csv',groups)
    if exceptions:table(TABLE/'异常与评分明细.csv',exceptions)
    print('Checks',len(groups),'groups',sum(x['n'] for x in groups),'answers',sum(x['technical'] for x in groups),'technical issues')
    return groups

def exposure():
    data=[]
    for p in sorted(TABLE.glob('原文重合_*.csv')):
        z=rows(p)
        assert len(z)==320 and len(set(x['qid']for x in z))==320
        a=z[0]['method']
        main={x['qid']:x for x in rows(TABLE/'test_逐题.csv') if x['method']==a}
        assert all(main[x['qid']]['upload']==x['upload']and 0<=int(x['longest'])<=int(x['covered'])<=int(x['upload']) for x in z)
        for g,arr in [('全体',z),('常规200',[x for x in z if main[x['qid']]['strict']=='']),('跨馆120',[x for x in z if main[x['qid']]['strict']!=''])]:
            data.append(dict(method=a,group=g,n=len(arr),
               **{k:mean(float(x[k]) for x in arr)for k in ['upload','share','longest']},
               pooled=sum(int(x['covered'])for x in arr)/sum(int(x['upload'])for x in arr),
               any_match=sum(int(x['covered'])>0 for x in arr),max_match=max(int(x['longest'])for x in arr)))
    if data:table(TABLE/'原文重合汇总.csv',data)

if __name__=='__main__':
    checkrecords()
    exposure()
