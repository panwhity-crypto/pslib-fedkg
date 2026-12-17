"""Data-quality checks before connection of the index to the QA module."""
from paths320 import *
from design320 import source, cases, canon, K, inherited
from collections import Counter,defaultdict
import itertools,re,unicodedata
from field320 import result

def norm0(q):
    t=re.sub(r"[A-Z]{2}-\d{4}-\d{3,4}","<ID>",q)
    t=re.sub(r"\d{4}年\d{1,2}月\d{1,2}日","<D>",t)
    t=re.sub(r"\d+","<N>",t)
    return re.sub(r"[一-鿿]{2}区[一-鿿]{1,4}(路|街|巷|大道|道)","<LOC>",t)

def audit():
    raw,roles=source()
    ds={p:read(DATA/(p+'.json'))for p in ['test','dev','validation','control','holdout']}
    regular,cross=ds['test'][:200],ds['test'][200:]
    dev=roles['dev']+roles['route']+ds['dev']+ds['validation']
    world=read(BASE/'world.json')['cases']
    bydoc={d:c['cid']for c in world for d in [c['doc_alert'],c.get('doc_case')]if d}
    old=[q for q in read(BASE/'questions_test6.json') if q['category']!='跨节点协同查询']
    docs=read(DATA/'docs.json')
    d={e['doc_id']:e for arr in docs.values()for e in arr}
    assert len(d)==sum(map(len,docs.values()))
    def group_ids(z):return set().union(*(cases(x,bydoc) for x in z))
    def inventory(set1,set2):
        return [len({fn(q['question'])for q in set1}&{fn(q['question']) for q in set2})for fn in (str,norm0,canon)]+[
            len({q['answer']for q in set1}&{q['answer']for q in set2}),len(group_ids(set1)&group_ids(set2))]
    summary={}
    for a,b in [('devall','test'),('devall','holdout'),('devall','control'),('test','holdout'),('test','control'),('control','holdout')]:
        check=inventory(dev if a=='devall' else ds[a],ds[b])
        summary[a+' vs '+b]=check
        assert not any(check),(a,b,check)
    examples=[]
    for i,j in [('old200',old),('revised320',ds['test'])]:
        for split,records in roles.items():
            for kind,norm in [('base',norm0),('extended',canon)]:
                known={norm(q['question'])for q in records}
                ans={q['answer']for q in records}
                support=group_ids(records)
                examples.append(dict(sample=i,partition=split,normalizer=kind,n=len(j),
                     same_form=sum(norm(q['question']) in known for q in j),
                     same_case=sum(bool(cases(q,bydoc)&support)for q in j),
                     same_gold=sum(q['answer'] in ans for q in j)))
    table(TABLE/'两种归一化规则复核.csv',examples)
    checks=Counter()
    for q in itertools.chain.from_iterable(ds.values()):
        if not q.get('fields'): continue
        gold=q['answer']
        assert result(q,gold)['strict'],q['qid']
        checks['gold']+=1
        for e in q['fields']:
            assert not result(q,gold.replace(e['value'],''))['strict']
            checks['omit']+=1
        if q['category'] in ('依赖','双对象'):
            a,b=[x['value']for x in q['fields'][:2]]
            inv=gold.replace(a,'___').replace(b,a).replace('___',b)
            assert not result(q,inv)['strict']
            checks['swap']+=1
        if q['category']=='双对象':
            short='，'.join(x['value'] for x in q['fields'])
            assert not result(q,short)['strict']
            checks['implicit']+=1
        if q['category']=='互补':
            tm=q['fields'][0]['value']
            assert not result(q,gold.replace(tm,tm.split('日')[0]+'日'))['strict']
            checks['date_only']+=1
    for q in regular:
        assert all(doc in d for doc in q['evidence_docs'])
        combined=''.join(d[id]['text'] for id in q['evidence_docs'])
        assert all(cid in combined for cid in q['case_ids'])
        if q['category']==K[3]:
            assert (BASE/q['image']).is_file()
            assert q['image_only'] not in combined
        if q['category']==K[1]:
            attrs=q['details']
            assert attrs['案由']in combined and attrs['金额']in combined and attrs['条号']in combined and attrs['处理']in combined
        if q['category']==K[2]:
            assert all(q['details']['嫌疑人'] in d[doc]['text'] for doc in q['evidence_docs'])
        if q['category']==K[0]:assert all(v in combined for v in q['details'].values())
    cases1=defaultdict(set)
    for q in ds['test']:
        for cid in q['case_ids']:cases1[cid].add(q['cluster'])
    assert max(map(len,cases1.values()))==1
    summary.update(templates=len({canon(q['question'])for q in ds['test']}), unique_answers=len({q['answer']for q in ds['test']}),
       clusters=len({q['cluster']for q in ds['test']}),image_cases=len({q['cluster']for q in regular if 'image'in q}),
       image_files=len({q['image'] for q in regular if 'image'in q}), checks=dict(checks),
       historical_test_image_cases=len(group_ids([q for q in regular if 'image'in q])&group_ids(old)),
       r11_reused_cross=len(cross))
    write(TABLE/'样本与评分核验.json',summary)
    print(summary)
    print(examples[0:2])
if __name__=='__main__':audit()
