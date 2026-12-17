"""Prespecified paired estimates. This module can run on portable question-level CSV files."""
from paths320 import *
import numpy as np, math,statistics,itertools
from collections import Counter,defaultdict
from design320 import K
G=20  # original text exposure window; only exposures() needs a local prediction log

def means(q):
    return sum(q)/len(q) if q else 0
def mcn(w,l):
    if not w+l:return 1.
    return min(1.,2*sum(math.comb(w+l,x)for x in range(min(w,l)+1))/(2**(w+l)))
def weights(objs,reps=10000,seed=121747):
    """Within-stratum cluster bootstrap. Keep original stratum shares, allow cluster sizes to vary."""
    rng=np.random.default_rng(seed)
    W=np.zeros((reps,len(objs)))
    strata=defaultdict(lambda:defaultdict(list))
    for j,a in enumerate(objs):
        t=a['category']
        st='block'if t in (K[0],K[1],K[2],K[4])else t
        strata[st][a['cluster']].append(j)
    n=0
    for st,clusters in strata.items():
        sz=len(clusters);n+=sz
        counts=rng.multinomial(sz,[1/sz]*sz,size=reps)
        mass=counts@np.array([len(v)for v in clusters.values()])
        scale=sum(map(len,clusters.values()))/len(objs)
        for j,v in enumerate(clusters.values()):
            W[:,v]=((counts[:,j]/mass)*scale)[:,None]
    assert np.allclose(W.sum(axis=1),1)
    return W,n
def compare(rows_):
    by=defaultdict(dict)
    for x in rows_:
        assert x['qid'] not in by[x['method']]
        by[x['method']][x['qid']]=x
    if not by.get('ours'):return []
    ids=sorted(by['ours'])
    for k,y in by.items():assert sorted(y)==ids,k
    def category(i):return by['ours'][i]['category']
    groups={'全体':ids}
    if len(ids)==320:
        groups.update({'常规200':[i for i in ids if category(i)in K[:5]],
                       '跨馆120':[i for i in ids if category(i)in K[5:]],
                       '排除法律280':[i for i in ids if category(i)!=K[1]],
                       '常规排除法律160':[i for i in ids if category(i)in K[:5] and category(i)!=K[1]],
                       '排除双对象280':[i for i in ids if category(i)!=K[7]],
                       '跨馆排除双对象80':[i for i in ids if category(i)in K[5:7]]})
        groups.update({c:[i for i in ids if category(i)==c]for c in K})
    res=[]
    for group,I in groups.items():
        A=[by['ours'][i]for i in I]
        W,n=weights(A)
        def vector(m,k):return np.array([float(by[m][i][k])for i in I])
        def add(a,b,k,X,Y,op='diff'):
            x,y=X.mean(),Y.mean()
            if op=='diff':
                vals=W@(X-Y);delta=x-y
                win=int(sum(X-Y>1e-10));loss=int(sum(Y-X>1e-10));tie=len(I)-win-loss
            else:
                denom=W@Y
                if (denom<=0).any():return
                vals=1-(W@X)/denom;delta=1-x/y;win=loss=tie=''
            low,high=np.quantile(vals,[.025,.975])
            res.append(dict(group=group,n=len(I),clusters=n,a=a,b=b,metric=k,op=op,estimate_a=x,estimate_b=y,
                  difference=delta,lo=low,hi=high,win=win,tie=tie,loss=loss,
                  mcnemar_exact=mcn(win,loss) if k in ('strict','ordinary')and n==len(I) else ''))
        for b in by:
            if b=='ours':continue
            add('ours',b,'fac_f1',vector('ours','fac_f1'),vector(b,'fac_f1'))
            if all(x['strict']not in (None,'')for x in A):
                for k in ['strict','ordinary']:add('ours',b,k,vector('ours',k),vector(b,k))
            if b in ('ev','fedrag_al','ragroute_al'):
                for k in ('upload','total_bytes'):add('ours',b,k,vector('ours',k),vector(b,k),'reduction')
        if 'ev'in by and 'ev1'in by:
            add('ev','ev1','fac_f1',vector('ev','fac_f1'),vector('ev1','fac_f1'))
            if 'ans1'in by:
                add('ours−ans1','ev−ev1','interaction',vector('ours','fac_f1')-vector('ans1','fac_f1'),
                    vector('ev','fac_f1')-vector('ev1','fac_f1'))
        if all(x in by for x in ['ans1','nopar','nostep']):
            add('ours−nopar','nostep−ans1','parallel_step_interaction',vector('ours','fac_f1')-vector('nopar','fac_f1'),
                vector('nostep','fac_f1')-vector('ans1','fac_f1'))
    return res

def overlap(tr,grams):
    known='\n'.join(t for _,t in tr.get('dispatch',[]))
    kg={known[i:i+G] for i in range(len(known)-G+1)}
    tot=cnt=longest=0
    for _,u in tr.get('upload',[]):
        tot+=len(u)
        start=end=0
        for i in range(len(u)-G+1):
            x=u[i:i+G]
            if x in grams and x not in kg:
                if i>end:start=end=i
                cnt+=i+G-end;end=i+G
                longest=max(longest,end-start)
    return tot,cnt,(cnt/tot if tot else 0),longest

def exposures(methods):
    from execute320 import fileof
    data=read(DATA/'docs.json')
    gram=set()
    for n,docs in data.items():
        for d in docs:
            t=d['title']+'\n'+d['text']
            gram.update(t[i:i+G]for i in range(len(t)-G+1))
    for arm in methods:
        dest=TABLE/('原文重合_'+arm+'.csv')
        if dest.exists() and len(rows(dest))==320:continue
        z=[]
        for q in read(DATA/'test.json'):
            p=fileof('test',q['qid'],arm)
            if not p.exists():break
            tr=read(p)['trace']
            tot,cnt,share,longest=overlap(tr,gram)
            z.append(dict(method=arm,qid=q['qid'],upload=tot,covered=cnt,share=share,longest=longest))
        if len(z)==320:
            table(dest,z)
            print('overlap',arm,means([x['share']for x in z]),flush=True)
def english():
    h=PUBLIC/'supplement/reference/history.csv.gz'
    with gzip.open(h,'rt',encoding='utf-8-sig')as fp:z=[x for x in csv.DictReader(fp)if x['dataset']=='2w17']
    groups=defaultdict(list)
    for x in z:
        for k in ['all',x['category']]:groups[x['method'],k].append(x)
    data=[]
    for (m,k),ls in groups.items():
        assert len(ls)==len({x['qid'] for x in ls})
        if k=='all':assert len(ls)==700
        data.append(dict(method=m,category=k,n=len(ls),**{f:means([float(x[f])for x in ls])for f in ['score','em','upload','overlap','longest']}))
    table(TABLE/'英文历史700题.csv',data)
def transitions(test,other):
    main={(x['qid'],x['method']):x for x in test}
    out=[]
    for e in other:
        a=main[e['qid'],e['method']]
        def pair(k):return [float(t[k])for t in [a,e]]
        out.append(dict(split=e['split'],qid=e['qid'],method=e['method'],original=a['question'],question=e['question'],
           answer1=a['answer'],answer2=e['answer'],strict1=a['strict'],strict2=e['strict'],f1_a=a['fac_f1'],f1_b=e['fac_f1'],
           same_text=int(a['answer']==e['answer']),change=int(float(e['strict'])-float(a['strict']))))
    return out
if __name__=='__main__':
    import sys
    if '--overlap' in sys.argv:
        exposures(['ours','ev','fedrag_al','fedrag','ragroute_al','ragroute'])
    english()
    for split in ['test','control','holdout','repeat','rewrite']:
        src=TABLE/(split+'_逐题.csv')
        if not src.exists():continue
        xs=rows(src)
        out=compare(xs)
        if out:table(TABLE/(split+'_配对分析.csv'),out)
        if split in ['repeat','rewrite']:
            table(TABLE/(split+'_前后对照.csv'),transitions(rows(TABLE/'test_逐题.csv'),xs))
