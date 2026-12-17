"""Secondary descriptive checks. Do not treat these as confirmatory contrasts.
All post-hoc subgroups use the original scores or explicitly labelled bounds.
"""
from paths320 import *
from analysis320 import weights
from design320 import K,canon
from collections import defaultdict,Counter
import math,statistics,sys
import numpy as np

def avg(z,k):return statistics.fmean(float(x[k])for x in z)
def stress(z,root):
    by=defaultdict(dict)
    for a in z:by[a['method']][a['qid']]=a
    A=by['ours'];ids=sorted(A)
    assert len(ids)==320 and all(t.keys()==A.keys()for t in by.values())
    def cross(i):return A[i]['category']in K[5:]
    shares=[];res=[]
    for comparator,b in by.items():
        if comparator=='ours':continue
        for scope,I in [('全体',ids),('无跨馆专设题',[i for i in ids if not cross(i)]),
                           ('排除既有案例的四类新编题',[i for i in ids if A[i]['category']in (K[0],K[1],K[2],K[4])]),
                           ('排除全部法律及双对象题',[i for i in ids if A[i]['category'] not in [K[1],K[7]]]),
                           ('排除全部法律及关联资料题',[i for i in ids if A[i]['category'] not in [K[1],K[2]]]),
                           ('非双对象题',[i for i in ids if A[i]['category']!=K[7]])]:
            X=[A[i]for i in I];Y=[b[i]for i in I]
            da=avg(X,'fac_f1')-avg(Y,'fac_f1')
            res.append(dict(group=scope,comparator=comparator,n=len(I),ours=avg(X,'fac_f1'),other=avg(Y,'fac_f1'),
                         delta=da,extra_calls=avg(X,'text_calls')-avg(Y,'text_calls')))
        reg=[i for i in ids if not cross(i)]
        cr=[i for i in ids if cross(i)]
        def mix(m,p):
            return avg([m[i]for i in reg],'fac_f1')*(1-p)+avg([m[i]for i in cr],'fac_f1')*p
        for p in [0,1/6,.25,.375,.5,.75,1]:
            u,v=mix(A,p),mix(b,p)
            shares.append(dict(comparator=comparator,cross_weight=p,ours=u,other=v,difference=u-v))
    table(root/'结构敏感性.csv',res)
    table(root/'题型份额敏感性.csv',shares)
    same=[]
    for arm,target in [('ours','ev'),('ans1','ev1')]:
        a=by[arm];b=by[target]
        for name,I in [('全体',ids),('实际下发问题及检索文本均相同',[i for i in ids if a[i]['query_digest']==b[i]['query_digest']and a[i]['context_digest']==b[i]['context_digest']]),
                       ('下发问题或检索文本不同',[i for i in ids if a[i]['query_digest']!=b[i]['query_digest']or a[i]['context_digest']!=b[i]['context_digest']])]:
            if not I:continue
            u=[a[i]for i in I];v=[b[i]for i in I]
            same.append(dict(arm=arm,reference=target,scope=name,n=len(I),answer=avg(u,'fac_f1'),evidence=avg(v,'fac_f1'),
                    difference=avg(u,'fac_f1')-avg(v,'fac_f1'),upload_reduction=1-avg(u,'upload')/avg(v,'upload'),
                    bytes_reduction=1-avg(u,'total_bytes')/avg(v,'total_bytes')))
    table(root/'相同检索记录.csv',same)
    # Clustered by shared sources, then by broad frames rather than literal question difference.
    from language320 import simplified
    import re
    def slot(q):
        s=simplified(q['question'])
        return re.sub('请|查阅|检索|列明|查明|核实|写明|请问|回答|查询','',s)
    checks=[]
    for l in ['ans1','nostep','nopar','ev','fedrag_al','central','noconf','noverify','noid']:
        if l not in by:continue
        endpoints=[A[i] for i in ids]
        dif=np.array([float(A[i]['fac_f1'])-float(by[l][i]['fac_f1'])for i in ids])
        # No bootstrap is applied to the eight coarse category means.
        for s in ['材料组','核心措辞','题型等权']:
            if s=='材料组':key=lambda q:q['cluster']
            elif s=='核心措辞':key=lambda q:(q['category'],slot(q))
            else:key=lambda q:q['category']
            gs=defaultdict(list)
            for j,t in enumerate(endpoints):gs[key(t)].append(j)
            remove=[float((dif.sum()-dif[idx].sum())/(len(ids)-len(idx)))for idx in gs.values()]
            checks.append(dict(arm=l,unit=s,groups=len(gs),all_diff=float(dif.mean()),min_leave_one=min(remove),
                            max_leave_one=max(remove),equal_group_mean=statistics.fmean(float(dif[idx].mean())for idx in gs.values())))
    table(root/'删组敏感性.csv',checks)
    totals=[]
    for c in K:
        I=[i for i in ids if A[i]['category']==c]
        x=[A[i] for i in I]
        totals.append(dict(category=c,n=len(I),step=sum(int(r['step'])for r in x),parallel=sum(int(r['parallel'])for r in x),
                 step_effect=avg(x,'fac_f1')-avg([by['nostep'][i]for i in I],'fac_f1'),
                 parallel_effect=avg(x,'fac_f1')-avg([by['nopar'][i]for i in I],'fac_f1'),
                 combined_effect=avg(x,'fac_f1')-avg([by['ans1'][i]for i in I],'fac_f1')))
    table(root/'结构触发与误拆.csv',totals)
def traces():
    from execute320 import fileof,cohort
    from field320 import norm,present
    import re
    data=[];diagnostics=[];gated=[];upt=[]
    for sp in ('test','holdout','repeat','rewrite','control'):
        if not (TABLE/(sp+'_逐题.csv')).exists():continue
        triggers=defaultdict(Counter)
        byid={q['qid']:q for q in cohort(sp)}
        for x in rows(TABLE/(sp+'_逐题.csv')):
            if x['method']!='ours':continue
            i=x['qid'];q=byid[i]
            tr=read(fileof(sp,i,'ours'))['trace']
            c=tr['steps']
            facts=q.get('fields',[])
            support=q.get('evidence_docs')or list({a['doc']for a in facts})
            fetched={did for step in c for node in step['cands']for did in node.get('ctx_docs',[])}
            if support:
                data.append(dict(split=sp,qid=i,category=q['category'],n_docs=len(support),retrieved=len(fetched.intersection(support)),
                             all_docs=int(set(support)<=fetched),missing='|'.join(sorted(set(support)-fetched)),score=x['fac_f1']))
            if not facts:continue
            stage=Counter()
            for f in facts:
                vs=[]
                for s,step in enumerate(c,1):
                    for a in step['cands']:
                        if a['node']!=f['node']:continue
                        gated0=bool(a.get('gated'))
                        has=present(f,norm(a.get('ctx','')))
                        returned=present(f,norm(a.get('answer','')))
                        accepted=returned and round(a.get('conf',0),2)>=.30
                        actual=present(f,norm(step['answer']))
                        vs.append([not gated0,has,has and returned,has and accepted,has and accepted and actual])
                result=[int(any(v)) for v in zip(*vs)]
                result.append(int(bool(result[-1]) and present(f,norm(x['answer']))))
                keys=['source_open','context','reply','qualified','step_answer','final']
                stage.update(dict(zip(keys,result)))
                gap='完整' if all(result)else ['来源馆均前置拒答','未在检索文本中检出','分馆答复未出现','低于置信阈值','步骤合并未出现','最终答复未出现'][result.index(0)]
                diagnostics.append(dict(split=sp,qid=i,category=q['category'],key=f['key'],field=f['label'],**dict(zip(keys,result)),gap=gap))
            if q['category']=='依赖':
                primary=c[0]['q']
                direct=bool(re.search(r'报警人|报警者|谁报|报案人|报案者|来电人',primary))
                reference=q['fields'][-2]['value'].strip('《》')
                upt.append(dict(split=sp,qid=i,caller_in_first=int(direct),title_in_later=int(any(reference in step['q']for step in c[1:])),
                         strict=x['strict'],fac_f1=x['fac_f1'],first=primary,later=' | '.join(s['q']for s in c[1:])))
            for k,v in stage.items():triggers[q['category']][k]+=int(v==len(facts))
            triggers[q['category']]['n']+=1;triggers[q['category']]['strict']+=int(x['strict'])
        for category,counts in triggers.items():gated.append(dict(split=sp,category=category,**counts))
    table(TABLE/'检索覆盖.csv',data)
    table(TABLE/'流转归因.csv',diagnostics)
    table(TABLE/'分馆核验.csv',gated)
    table(TABLE/'锚定核验.csv',upt)
if __name__=='__main__':
    if '--archive' in sys.argv:
        root=PUBLIC/'work'/'study320-verify'
        stress(rows(root/'test_items.csv'),root)
    else:
        stress(rows(TABLE/'test_逐题.csv'),TABLE)
        traces()
