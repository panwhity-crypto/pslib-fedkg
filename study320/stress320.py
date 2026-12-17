"""Secondary checks on fixed outputs. These do not rescore any manuscript table."""
import re,sys,statistics,math
from collections import defaultdict,Counter
from paths320 import *
from portable320 import RELEASE,close
from field320 import norm,present
from sensitivity320 import check
from design320 import K
DST=PUBLIC/'work'/'study320-verify'
def regular_values(q):
    """Count literal annotated values with a guard against digit substring matches.
    Listing questions also require the case numbers appearing in the annotation.
    This measures textual presence, NOT semantic accuracy, exact pairing or precision.
    """
    tokens=[]
    for key,v in q['details'].items():
        if q['category']==K[4]:tokens.append(key)
        tokens.extend(v if isinstance(v,list) else [v])
    return list(dict.fromkeys(norm(t) for t in tokens))
def literal(t,v):
    p=(r'(?<![0-9])' if v[0].isdigit() else '')+re.escape(v)+(r'(?![0-9])'if v[-1].isdigit()else '')
    return bool(re.search(p,t))
def main():
    info=read(RELEASE/'index.json')
    for name,d in info['files'].items():assert sha(RELEASE/name)==d,name
    det=read(RELEASE/'details.json.gz')
    raw=read(RELEASE/'benchmark.json.gz')
    answers=read(RELEASE/'test_answers.json.gz')
    q={x['qid']:x for x in raw['test.json']}
    docs={d['doc_id']:d for vv in raw['docs.json'].values() for d in vv}
    by=defaultdict(dict)
    for x in answers:by[x['method']][x['qid']]=x
    assert all(set(i)==set(q) for i in by.values())
    # Answer-key sanity checks, independent of model outputs.
    voters=[a for a in q.values() if a.get('details')]
    facts=[]
    for a in voters:
        tokens=regular_values(a)
        assert all(literal(norm(a['answer']),v) for v in tokens),(a['qid'],tokens,a['answer'])
        if a['category']==K[2]:
            # Test names against the *entire* new collection, including historical materials.
            who=a['details']['嫌疑人']
            assert {did for did,d in docs.items() if who in d['text'] or who in d['title']}==set(a['evidence_docs']),a['qid']
        for m,z in by.items():
            y=z[a['qid']]
            b=norm(y['answer'])
            hits=sum(literal(b,v)for v in tokens)
            facts.append(dict(qid=a['qid'],category=a['category'],method=m,n=len(tokens),hit=hits,
                       share=hits/len(tokens),all_seen=int(hits==len(tokens)),fac_f1=y['fac_f1']))
    assert len(facts)==200*len(by)
    table(DST/'regular_literal.csv',facts)
    summaries=[]
    for m in by:
        for k in K[:5]+['常规200']:
            z=[a for a in facts if a['method']==m and (k=='常规200'or a['category']==k)]
            summaries.append(dict(method=m,group=k,n=len(z),mean_share=statistics.fmean(a['share']for a in z),
                                  all_seen=sum(a['all_seen']for a in z)))
    table(DST/'regular_literal_summary.csv',summaries)
    # For each pair separately allow any [0,1] score on either potentially affected item.
    # The resulting intervals are algebraic bounds, not confidence intervals.
    risks={(x['method'],x['qid']):x['issues']for x in det['异常与评分明细.csv'] if x['split']=='test'}
    for t in det['完整性与截断.csv']:
        if t['split']=='test':assert int(t['cut_questions'])==sum('达到输出上限'in w for (m,i),w in risks.items() if m==t['method'])
    bounds=[]
    for m,z in by.items():
        if m=='ours':continue
        for scope in ('length','length_or_claim_cap','all_flags'):
            def risk(t):
                return '达到输出上限'in risks.get((t['method'],t['qid']),'') or (scope!='length' and max(len(t['pred']),len(t['gold']))==15) or (
                     scope=='all_flags' and (t['method'],t['qid']) in risks)
            def score(x,v):return v if risk(x)else float(x['fac_f1'])
            a=by['ours']
            pairs=[(a[i],z[i]) for i in q]
            low=statistics.fmean(score(x,0)-score(y,1) for x,y in pairs)
            high=statistics.fmean(score(x,1)-score(y,0) for x,y in pairs)
            observed=statistics.fmean(float(x['fac_f1'])-float(y['fac_f1']) for x,y in pairs)
            assert low-1e-12<=observed<=high+1e-12
            bounds.append(dict(a='ours',b=m,scope=scope,flagged_a=sum(risk(x)for x,y in pairs),
                 flagged_b=sum(risk(y)for x,y in pairs),observed=observed,least=low,most=high))
    table(DST/'score_bounds.csv',bounds)
    reviewed=0
    for t in det['格式复核逐题.csv']:
        sp=t['split']
        a=next(z for z in raw[('test' if sp in ('repeat','rewrite')else sp)+'.json']if z['qid']==t['qid'])
        r=check(a,t['answer'])
        assert all(t[k]==str(v) for k,v in r.items())
        reviewed+=1
    assert reviewed==2016
    review=read(RELEASE/'review.json.gz')['records']
    flows={(x['qid'],x['field']):x for x in det['test_溯源.csv']}
    payload=read(RELEASE/'messages.json.gz')
    streams={x['i']:x for x in payload['streams']if x['m']=='ours' and x['sp']=='test'}
    total=Counter()
    for card in review:
        if card['sp']!='test':continue
        i=card['id']
        rec=streams[i]
        text=payload['text']
        flatten=[c for step in card['steps'] for c in step['c']]
        assert len(flatten)==len(rec['ctx'])==len(rec['u'])
        for c,(n,lines)in zip(flatten,rec['u']):
            assert c[0]==n and '\n'.join(text[j]for j in lines)==f"{c[3]}｜置信度{c[2]:.2f}"
        for f in q[i].get('fields',[]):
            ref=flows.pop((i,f['label']))
            candidates=[]
            for c,(n,lines)in zip(flatten,rec['ctx']):
                assert n==c[0]
                if n!=f['node']or c[1]:continue
                ct='\n'.join(text[j]for j in lines)
                if not present(f,norm(ct)):continue
                has=present(f,norm(c[3]))
                candidates.append((has,has and c[2]>=.3))
            inc=any(x[1]for x in candidates)
            last=present(f,norm(by['ours'][i]['answer']))
            values=dict(retrieved=bool(candidates),uploaded=any(x[0]for x in candidates),eligible=inc,in_answer=last,linked=inc and last)
            assert all(int(ref[k])==v for k,v in values.items())
            total.update(values)
    assert not flows
    print('Verified 200 literal reference lists, 40 linked-person sets,',reviewed,'format checks. Matched fields',dict(total))
    for x in summaries:
        if x['group']=='常规200' and x['method']in ['ours','ev','ans1','fedrag_al']: print(x)
    for x in bounds:
        if x['scope']=='length_or_claim_cap' and x['b']in ['ev','ans1','fedrag_al','ragroute_al']: print(x)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without -O')
    main()
