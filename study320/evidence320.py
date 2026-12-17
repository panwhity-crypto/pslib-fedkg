"""Independent index audit. No outputs or labels from this script enter inference."""
from paths320 import *
from index320 import load_nodes,NIDS
from field320 import norm,stamps,present,TITLE
from design320 import K
from collections import Counter,defaultdict
import re,sys

def inventory():
    nodes=load_nodes(central=False)
    mats={}
    rows=[]
    for n,lib in nodes.items():
        mats[n]={
            'body':'\n'.join(d['title']+'\n'+d['text']for d in lib.docs),
            'image':'\n'.join(x['desc']for x in lib.images),
            'summary':'\n'.join(str(x) for x in lib.doc_sum.values()),
            'entities':'\n'.join(x['name']+' '+x['desc']for x in lib.nodes.values()),
            'relations':'\n'.join(f'{a} {b} '+x.get('desc','')for a,b,x in lib.G.edges(data=True))}
        rows.append(dict(node=n,docs=len(lib.docs),images=len(lib.images),chunks=len(lib.chunks),entities=len(lib.nodes),
              relations=lib.G.number_of_edges(),**{k+'_chars':len(t)for k,t in mats[n].items()}))
    table(TABLE/'索引覆盖.csv',rows)
    alltext={n:norm('\n'.join(t.values()))for n,t in mats.items()}
    alltimes={n:set(stamps(t)) for n,t in alltext.items()}
    tests=[];removals=[];overview=[]
    for split in ('test','control','holdout','dev','validation'):
        for q in read(DATA/(split+'.json')):
            if not q.get('fields'):continue
            availability=defaultdict(set)
            need=set()
            for f in q['fields']:
                val=norm(f['value']);hits=[]
                for n,t in alltext.items():
                    found=(stamps(val)[0] in alltimes[n] if f['key']=='time' else val.strip('《》') in t)
                    if found:hits.append(n);availability[n].add(f['label'])
                owner=f['node'];need.add(f['label'])
                tests.append(dict(split=split,qid=q['qid'],key=f['key'],role=f['label'],node=owner,value=f['value'],
                              hits='|'.join(hits),missing_source=int(owner not in hits),unique_holder=int(hits==[owner])))
            max_single=max(map(len,availability.values()),default=0)
            ok=0
            for n in q['nodes']:
                missing=need-set().union(*(availability[k]for k in NIDS if k!=n))
                removals.append(dict(split=split,qid=q['qid'],target=n,lost='|'.join(sorted(missing)),n_lost=len(missing)))
                ok+=bool(missing)
            overview.append(dict(split=split,qid=q['qid'],category=q['category'],required_nodes=len(q['nodes']),
               checked_nodes=ok,n_fields=len(need),max_one=max_single,necessary=int(max_single<len(need) and ok==len(q['nodes']))))
    table(TABLE/'索引核查字段.csv',tests)
    table(TABLE/'移除必要馆.csv',removals)
    table(TABLE/'单馆可答界限.csv',overview)
    imrows=[]
    for q in read(DATA/'test.json'):
        if 'image'not in q:continue
        lib=nodes[q['nodes'][0]]
        source=next(im for im in lib.images if im['doc_id']==q['evidence_docs'][0])
        test=lambda v:re.sub('[·•.\\s]','',norm(v))
        imrows.append(dict(qid=q['qid'],doc=source['doc_id'],image=q['image'],hash=sha(BASE/q['image']),
                   value=q['image_only'],vl_has_literal=int(test(q['image_only'])in test(source['desc'])),
                   vl_alnum=int(re.sub(r"[^0-9A-Z\u3400-\u9fff]","",norm(q['image_only'])) in re.sub(r"[^0-9A-Z\u3400-\u9fff]","",norm(source['desc']))),
                   vl_transcript=source['desc']))
    table(TABLE/'附图转写核验.csv',imrows)
    print('necessity',Counter((x['split'],x['necessary'])for x in overview),'no source',sum(x['missing_source']for x in tests))
    print('image extraction',sum(v['vl_has_literal']for v in imrows),'of',len(imrows),'ignore punctuation',sum(v['vl_alnum']for v in imrows))
    print('removal checks',Counter((x['split'],bool(x['n_lost'])) for x in removals))
if __name__=='__main__':inventory()
