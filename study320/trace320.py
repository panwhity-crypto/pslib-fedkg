"""Audit synthetic interlibrary messages and catalogue support, without a model.
The export contains no DB or provider metadata. It only stores the rendered texts
needed to check the reported transport, literal overlap and source coverage.
"""
from paths320 import *
from field320 import norm,stamps,present,CODE
from collections import defaultdict,Counter
import sys,math
ROOT=HERE/'reference'
OUT=PUBLIC/'work'/'study320-verify'
LIB=['N1','N2','N3','N4','N5']
G=20
def export():
    from execute320 import fileof
    from index320 import load_nodes
    lookup={}
    def code(s):
        return [lookup.setdefault(t,len(lookup))for t in s.split('\n')]
    def parts(stream):return [[site,code(text)]for site,text in stream]
    allruns=[]
    for sp in ['test','control','holdout','repeat','rewrite']:
        for a in rows(TABLE/(sp+'_逐题.csv')):
            m,i=a['method'],a['qid']
            t=read(fileof(sp,i,m))['trace']
            # Inter-site traffic is zero when the whole method runs at a single site.
            up=parts(t['upload'])if m not in ['central','single']else []
            down=parts(t['dispatch'])if m not in ['central','single']else []
            rec=dict(sp=sp,i=i,m=m,u=up,d=down)
            if m in ['ours','ev','ans1','ev1']:
                rec['ctx']=[[c['node'],code(c.get('ctx',''))]for step in t['steps']for c in step['cands']]
            allruns.append(rec)
    aux={}
    for n,lib in load_nodes(central=False).items():
        aux[n]={
            'image':code('\n'.join(x['desc']for x in lib.images)),
            'summary':code('\n'.join(str(x)for x in lib.doc_sum.values())),
            'entities':code('\n'.join(x['name']+' '+x['desc']for x in lib.nodes.values())),
            'relations':code('\n'.join(f'{a} {b} '+x.get('desc','')for a,b,x in lib.G.edges(data=True)))}
    write(ROOT/'messages.json.gz',dict(text=list(lookup),streams=allruns,aux=aux))
    print('Unique lines',len(lookup),'streams',len(allruns))
def grams(s):return (s[j:j+G]for j in range(len(s)-G+1))
def windows(up,down,catalog):
    exclude=set(grams('\n'.join(s for _,s in down)))
    covered=longest=0
    for _,s in up:
        start=end=0
        for j,k in enumerate(grams(s)):
            if k in catalog and k not in exclude:
                if j>end:start=end=j
                covered+=j+G-end
                end=j+G
                longest=max(end-start,longest)
    return covered,longest
def check():
    info=read(ROOT/'index.json')
    assert info['files']['messages.json.gz']==sha(ROOT/'messages.json.gz')
    sources=read(ROOT/'benchmark.json.gz')
    details=read(ROOT/'details.json.gz')
    raw=read(ROOT/'messages.json.gz')
    def line(obj):return '\n'.join(raw['text'][e]for e in obj)
    def unfold(obj):return [[n,line(ix)]for n,ix in obj]
    catalog=set()
    body={}
    docs=sources['docs.json']
    for n,z in docs.items():
        for d in z:catalog.update(grams(d['title']+'\n'+d['text']))
        body[n]=norm('\n'.join([*(d['title']+'\n'+d['text']for d in z),*(line(e)for e in raw['aux'][n].values())]))
    bytime={n:set(stamps(body[n]))for n in LIB}
    bycode={n:set(CODE.findall(body[n]))for n in LIB}
    gaps={(x['split'],x['qid'],x['target']):x for x in details['移除必要馆.csv']}
    expected={(x['split'],x['qid'],x['role']):x for x in details['索引核查字段.csv']}
    proof=[]
    for sp in ['test','control','holdout','dev','validation']:
        for q in sources[sp+'.json']:
            if not q.get('fields'):continue
            need=set()
            avail=defaultdict(set)
            flexible=defaultdict(set)
            for f in q['fields']:
                val=norm(f['value'])
                label=f['label']
                need.add(label)
                for n in LIB:
                    found=(stamps(val)[0]in bytime[n])if f['key']=='time'else val.strip('《》') in body[n]
                    if found:avail[n].add(label)
                    if found or (f['key']=='code' and val.replace('DA-','') in bycode[n]):flexible[n].add(label)
                have=[n for n in LIB if label in avail[n]]
                assert f['node']in have and '|'.join(have)==expected[sp,q['qid'],label]['hits']
            def miss(x,n):return sorted(need-set().union(*(x[k]for k in LIB if k!=n)))
            for n in q['nodes']:
                lost=miss(avail,n)
                easy=miss(flexible,n)
                assert '|'.join(lost)==gaps[sp,q['qid'],n]['lost']
                if sp in ['holdout','test']:
                    assert lost and max(map(len,avail.values()))<len(need)
                proof.append(dict(split=sp,qid=q['qid'],target=n,lost='|'.join(lost),flexible_code_lost='|'.join(easy)))
    assert len(proof)==len(gaps)
    table(OUT/'removal_audit.csv',proof)
    print('Removal checks with missing support (canonical, flexible codes, total):')
    for sp in ['test','holdout','control']:
        z=[x for x in proof if x['split']==sp]
        print(sp,sum(bool(x['lost'])for x in z),sum(bool(x['flexible_code_lost'])for x in z),len(z))
    refs={(x['method'],x['qid']):x for name,records in details.items()if name.startswith('原文重合_')for x in records}
    cases={}
    for sp in info['splits']:
        for x in read(ROOT/(sp+'_answers.json.gz')):cases[sp,x['qid'],x['method']]=x
    checkrows=[]
    scores=0
    for row in raw['streams']:
        sp,i,m=row['sp'],row['i'],row['m']
        a=cases.pop((sp,i,m))
        u=unfold(row['u'])
        d=unfold(row['d'])
        measures=dict(upload=sum(len(t)for _,t in u),dispatch=sum(len(t)for _,t in d),
              up_bytes=sum(len(t.encode())for _,t in u),down_bytes=sum(len(t.encode())for _,t in d))
        measures['total_bytes']=measures['up_bytes']+measures['down_bytes']
        assert all(int(a[k])==v for k,v in measures.items())
        if m not in ['central','single']:assert hashjson(d)==a['query_digest']
        if 'ctx'in row:
            ct=unfold(row['ctx'])
            assert hashjson(ct)==a['context_digest']
            if m in ['ev','ev1']:assert u==[[n,t]for n,t in ct if t]
        c=h=''
        if sp=='test' and (m,i)in refs:
            c,h=windows(u,d,catalog)
            target=refs[m,i]
            assert c==int(target['covered']) and h==int(target['longest'])
            assert math.isclose(float(target['share']),c/measures['upload']if measures['upload']else 0.,abs_tol=1e-12)
            scores+=1
        checkrows.append(dict(split=sp,qid=i,method=m,**measures,covered=c,longest=h))
    assert not cases and scores==len(refs)==1920
    table(OUT/'traffic_audit.csv',checkrows)
    print('Traffic',len(checkrows),'original-text window checks',scores)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without -O')
    if sys.argv[1:]==['--export']:export()
    elif not sys.argv[1:]:check()
    else:raise SystemExit('No arguments required. Use --export only when producing an archive.')
