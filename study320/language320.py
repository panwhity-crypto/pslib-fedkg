"""Additional string-similarity checks. No response, score or method input is used.
The diagnostic normalizer discards formulaic lead clauses and masks variable literals.
Its output measures shared wording, not semantic equivalence or independent trials.
"""
from paths320 import *
from design320 import source,canon,cases,K
from offline320 import norm0
from collections import Counter
import re,unicodedata,statistics

def simplified(text):
    z=unicodedata.normalize('NFKC',text)
    z=re.sub('每个姓名前请保留对应的完整案号。?','',z)
    z=re.sub(r'[A-Z]{1,6}[-－]\d+(?:[-－]\d+)+','编号',z)
    z=re.sub(r'《[^》]+》','题名',z)
    z=re.sub(r'[“「][^”」]+[”」]','短语',z)
    z=re.sub(r'[\u3400-\u9fff]某[\u3400-\u9fff]','某人',z)
    z=re.sub(r'\d+年\d+月\d+日|\d+','数字',z)
    z=re.sub(r'[\u4e00-\u9fff]{2}区(?:[\u4e00-\u9fff]{1,4}?(?:街|路|巷|大道))?','区街',z)
    # Remove initial catalogue and polite phrases when followed by a substantive question.
    head,sep,tail=remainder(z)
    if sep and len(tail)>=9 and len(head)<25 and not re.search(r'谁|哪|如何|几|什么|多少|何时|案由|金额|嫌疑人|报警人|编号及',head):
        if re.search(r'编号|查阅|根据|核实|记录|核对|留意|关于|资料',head):z=tail
    return re.sub(r'\W+|(?:^请|^帮我|^需要|^我想|^查阅|^查明|^请问|^请帮我|^我需要)|编号|题名|数字|区街|某人|短语','',z)

def remainder(z):
    a=re.split(r'([。,\n])',z,maxsplit=1)
    return a if len(a)==3 else (z,'','')

def grams(s):
    return set(zip(s,s[1:]))
def pair(x,y):
    return 2*len(x&y)/(len(x)+len(y)) if x or y else 0.
def run():
    _,groups=source()
    raw=read(BASE/'questions_test6.json')
    test=read(DATA/'test.json')
    new=read(DATA/'holdout.json')
    control=read(DATA/'control.json')
    bydoc={d:c['cid']for c in read(BASE/'world.json')['cases']for d in (c['doc_alert'],c.get('doc_case')) if d}
    def objects(q):return set(q.get('case_ids',[])) | cases(q,bydoc)
    report=[];neighbors=[]
    for name,xs in [('old240',raw),('test',test),('holdout',new),('control',control)]:
        for label,tr in [*groups.items(),('all',sum(groups.values(),[]))]:
            exact={q['question']for q in tr}
            masks=[{fn(q['question'])for q in tr} for fn in [norm0,canon,simplified]]
            answers={q['answer']for q in tr}
            used=set().union(*(objects(q) for q in tr))
            shared=set().union(*(objects(q) for q in xs)) & used
            report.append(dict(sample=name,partition=label,n=len(xs),train_n=len(tr),
                exact=sum(q['question'] in exact for q in xs),
                **{k:sum(fn(q['question'])in m for q in xs)for k,fn,m in zip(['base','extended','stripped'],[norm0,canon,simplified],masks)},
                same_gold=sum(q['answer']in answers for q in xs),
                case_questions=sum(bool(objects(q)&used)for q in xs),common_cases=len(shared)))
            if label!='all':continue
            db=[(grams(simplified(q['question'])),q)for q in tr]
            for q in xs:
                core=simplified(q['question'])
                key=grams(core)
                sim,idx=max((pair(key,a),i) for i,(a,_)in enumerate(db))
                v=db[idx][1]
                neighbors.append(dict(sample=name,qid=q['qid'],category=q['category'],question=q['question'],
                    stripped=core,similarity=sim,nearest_id=v['qid'],nearest=v['question'],nearest_core=simplified(v['question'])))
    table(TABLE/'问法与案例交叉复核.csv',report)
    table(TABLE/'最近开发问法.csv',neighbors)
    within=[]
    for category in K+['全体']:
        a=[x for x in neighbors if x['sample']=='test'and x['category']in ([category]if category!='全体' else K)]
        d=[x['similarity']for x in a]
        b=Counter(x['stripped'] for x in a)
        within.append(dict(category=category,n=len(a),core_forms=len(b),largest_family=max(b.values()),
          median_dice=statistics.median(d),max_dice=max(d),high_similarity=sum(t>=.8 for t in d)))
    table(TABLE/'问法集中度.csv',within)
    print([x for x in report if x['partition']=='all' or x['sample']=='old240'and x['partition']=='dev'])
    print(within[-1])
if __name__=='__main__':run()
