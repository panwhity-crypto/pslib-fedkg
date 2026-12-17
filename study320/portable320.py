"""Read portable evaluation results or create them from a completed local run.
No access to any API, remote cache, or private system paths is necessary for verification.
"""
import argparse,hashlib,math,sys,gzip,json
from collections import defaultdict,Counter
from paths320 import *
from field320 import result

RELEASE=HERE/'reference'
def close(x,y):return math.isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-10)
def checkscore(j):
    pc,rc=len(j['pred']),len(j['gold'])
    if not pc or not rc:return 0,0,0
    assert len(j['p'])==pc and len(j['r'])==rc
    assert set(j['p']+j['r'])<={0,1}
    p=sum(j['p'])/pc;r=sum(j['r'])/rc
    return p,r,2*p*r/(p+r) if p+r else 0.
def publish():
    from execute320 import fileof,cohort,ALL,fingerprint,LOCKFILE
    if not LOCKFILE.exists() or read(LOCKFILE)['fingerprint']!=fingerprint():
        raise ValueError('Frozen version mismatch')
    RELEASE.mkdir(exist_ok=True)
    version=hashjson(fingerprint())
    info={'version':version,'splits':{},'files':{}}
    catalog=set()
    def put(name,data):
        write(RELEASE/name,data)
        catalog.add(name)
    for split in ('test','holdout','control','repeat','rewrite'):
        qs=cohort(split)
        path=TABLE/(split+'_逐题.csv')
        if not path.exists():continue
        records=rows(path)
        items={q['qid']:q for q in qs}
        counts=Counter(x['method']for x in records)
        for arm,n in counts.items():
            assert n==len(qs) and arm in ALL
        info['splits'][split]=dict(counts)
        exported=[]
        for x in records:
            q=items[x['qid']]
            assert x['version']==version and q['question']==x['question'] and x['gold']==q['answer']
            j=read(fileof(split,x['qid'],x['method'],True))
            assert j['key']==hashjson([q['question'],x['answer'],q['answer']])
            p,r,f=checkscore(j)
            assert close(f,x['fac_f1'])
            # Whitelist only the synthetic response, mechanical counts and factual judgements.
            rec={k:v for k,v in x.items()if k not in ('question','gold','version','elapsed','answer_digest')}
            rec.update({k:j[k]for k in ('pred','gold','p','r')})
            exported.append(rec)
        put(split+'_answers.json.gz',exported)
        put(split+'_questions.json.gz',qs)
    assert {s:(len(c),set(c.values()).pop()) for s,c in info['splits'].items()}=={
        'test':(15,320),'holdout':(4,24),'control':(2,24),'repeat':(1,24),'rewrite':(2,24)}
    bundle={}
    for p in sorted(TABLE.glob('*.csv')):
        if p.name.startswith(('原文重合','移除必要馆','两种归一化规则复核','索引核查字段','单馆可答界限','馆藏索引','跨馆字段出处',
                    '完整性与截断','索引覆盖','模块触发与调用','分题型净增益','答全格式敏感性','问法集中度','问法与案例交叉复核','英文历史700题',
                    '附图转写核验','异常与评分明细','格式复核逐题','分组成本','删组敏感性','开发与测试交叉','结构敏感性','相同检索记录','分馆核验','检索覆盖','结构触发与误拆','流转归因','题型份额敏感性','锚定核验','截断稳健性')) or p.name.endswith(('_配对分析.csv','_前后对照.csv','_溯源.csv','_汇总.csv','_覆盖.csv')):
            bundle[p.name]=rows(p)
    from review320 import data
    put('review.json.gz',data())
    put('benchmark.json.gz',{name:read(DATA/name) for name in read(DATA/'manifest.json')})
    put('development.json.gz',{sp:read(WORK/label)for sp,label in [('dev1','开发一版本.json'),('dev2','开发二版本.json')]})
    for sp in ('dev1','dev2','validation'):
        ls=rows(TABLE/(sp+'_逐题.csv'))
        put(sp+'_development.json.gz',[{k:r[k]for k in ('split','qid','category','method','question','gold','answer','strict','fac_f1','version')}for r in ls])
    put('details.json.gz',bundle)
    put('frozen.json',read(LOCKFILE))
    from trace320 import export as trace_export
    trace_export()
    catalog.add('messages.json.gz')
    for name in sorted(catalog):info['files'][name]=sha(RELEASE/name)
    write(RELEASE/'index.json',info)
    print('Portable files',len(catalog))
def verify(stats=False):
    root=PUBLIC/'work'/'study320-verify'
    root.mkdir(exist_ok=True,parents=True)
    info=read(RELEASE/'index.json')
    for name,d in info['files'].items():assert sha(RELEASE/name)==d,name
    locked=read(RELEASE/'frozen.json')['fingerprint']
    for name,d in locked['programs'].items():assert hashlib.sha256((PUBLIC/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==d,name
    assert hashjson(locked)==info['version']
    raw=read(RELEASE/'benchmark.json.gz')
    bdir=root/'benchmark'
    for name,v in raw.items():
        assert Path(name).name==name
        write(bdir/name,v)
    checks={k:sha(bdir/k)for k in sorted(raw)}
    write(bdir/'manifest.json',checks)
    assert sha(bdir/'manifest.json')==locked['manifest']
    assert sum(map(len,raw['docs.json'].values()))==1563
    for sp,fp in read(RELEASE/'development.json.gz').items():
        for key,h in fp['programs'].items():
            v=HERE/sp/Path(key).name if key.startswith('study320/')else None
            if not v or not v.exists():v=PUBLIC/key
            assert hashlib.sha256(v.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h
        d=read(RELEASE/(sp+'_development.json.gz'))
        assert len(d)==108 and all(x['version']==hashjson(fp)for x in d)
    assert len(read(RELEASE/'validation_development.json.gz'))==8
    details=read(RELEASE/'details.json.gz')
    cards={(v['sp'],v['id']):v for v in read(RELEASE/'review.json.gz')['records']}
    assert len(cards)==sum(next(iter(c.values()))for c in info['splits'].values())
    for name,ls in details.items():table(root/name,ls)
    for split,counts in info['splits'].items():
        rec=read(RELEASE/(split+'_answers.json.gz'))
        qs=read(RELEASE/(split+'_questions.json.gz'))
        items={q['qid']:q for q in qs}
        if split=='test': assert len(items)==320 and sorted(Counter(q['category']for q in qs).values())==[40]*8
        seen=set();groups=defaultdict(list);flat=[]
        for x in rec:
            key=x['qid'],x['method']
            assert key not in seen
            seen.add(key)
            q=items[x['qid']]
            assert x['category']==q['category'] and x['split']==split
            card=cards[split,x['qid']]
            view=next(t for t in card['a']if t['m']==x['method'])
            assert view['a']==x['answer'] and close(view['f'],x['fac_f1']) and view['s']==x['strict']
            assert card['q']==q['question'] and card['g']==q['answer']
            p,r,f=checkscore(x)
            assert close(x['fac_f1'],f) and close(x['precision'],p) and close(x['recall'],r)
            a=result(q,x['answer'])
            if a:assert int(x['strict'])==a['strict'] and int(x['ordinary'])==a['complete']
            for g in (q['category'],'all','cross'if 'fields'in q else 'regular'):groups[x['method'],g].append(x)
            flat.append({k:v for k,v in x.items()if k not in ['pred','gold','p','r']}|dict(question=q['question'],gold=q['answer']))
        assert dict(Counter(x['method'] for x in rec))==counts
        assert all(n==len(qs)for n in counts.values())
        table(root/(split+'_items.csv'),flat)
        out=[]
        for (arm,group),ls in groups.items():
            key=lambda k:sum(float(a[k])for a in ls)/len(ls)if all(a[k]!=''for a in ls)else ''
            out.append(dict(method=arm,group=group,n=len(ls),**{k:key(k)for k in ('fac_f1','strict','ordinary','upload','total_bytes','text_calls')}))
        table(root/(split+'_summary.csv'),out)
        if split=='test':
            for line in details.get('test_配对分析.csv',[]):
                if line['group']not in ('全体','跨馆120','常规200') or line['metric']not in ('fac_f1','upload','strict','total_bytes'):continue
                g={'全体':'all','跨馆120':'cross','常规200':'regular'}[line['group']]
                vals=[next(row[line['metric']]for row in out if row['group']==g and row['method']==line[k])for k in ('a','b')]
                diff=vals[0]-vals[1]if line['op']=='diff'else 1-vals[0]/vals[1]
                assert close(diff,line['difference'])
        if stats:
            from analysis320 import compare
            estimated=compare(flat)
            expected=details.get(split+'_配对分析.csv',[])
            assert bool(expected) == (len(counts)>1)
            assert len(expected)==len(estimated)
            for source,row in zip(expected,estimated):
                for k,v in row.items():
                    if k in ['lo','hi','estimate_a','estimate_b','difference','mcnemar_exact'] and v!='':assert close(source[k],v),(k,source,row)
                    else:assert source[k]==str(v),(k,source[k],v)
            if estimated:table(root/(split+'_bootstrap.csv'),estimated)
        print('Verified',split,len(qs),'questions,',len(counts),'arms,',len(seen),'records')
    print('Offline numerical reconstruction. This does not regenerate model responses.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Do not disable the audit checks with -O')
    if sys.argv[1:]==['--export']:publish()
    elif sys.argv[1:] not in ([],['--stats']):raise SystemExit('Use --stats for CIs (NumPy), --export only for the archive producer.')
    verify(stats=sys.argv[1:]==['--stats'])
