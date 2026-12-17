"""Post hoc diagnostic only. Does not alter the locked metric or any stored answer.
This checks two common formatting choices across *all* available paired runs:
(1) a split date and time, (2) an unambiguous pair printed name then identifier.
It also checks whether pairs occur in the order requested by the question.
These results must not replace field320.result in main tables.
"""
from paths320 import *
from field320 import norm,PERSON,CID,result,NEGATIVE,CODE,TITLE,stamps
from collections import defaultdict,Counter
import re
from datetime import datetime

def rejoin(t):
    # Normalise punctuation and date/time field labels only. No reference value in the pattern.
    s=norm(t)
    s=re.sub(r'(?<=日)[，,。；;、]?(?:(?:接报|报警|报案)?(?:的)?(?:(?:具体)?时分|(?:小?时|小时)和分钟|(?:具体)?时间|小时)(?:分别)?(?:是|为|:)?|(?:的)?(?:为|是|:))?(?=[0-9]{1,2}(?:时|点|:|[,;，；]))','',s)
    s=re.sub(r'(?<=日)(\d{1,2})(?:时|点)?[,;，；](?:报警的)?分钟(?:是|为|:)?(\d{1,2})(?:分)?(?!\d)',r'\1时\2分',s)
    return s

def pairscan(q,ans):
    t=norm(ans)
    hits=sorted([(m.start(),m.group(),'id')for m in CID.finditer(t)]+[(m.start(),m.group(),'name')for m in PERSON.finditer(t)])
    if len(hits)!=4:return None
    pairs=[]
    for a,b in (hits[:2],hits[2:]):
        if a[2]==b[2] or b[0]-a[0]>42:return None
        if a[2]=='id':pairs.append([a[1],b[1]])
        else:pairs.append([b[1],a[1]])
    return pairs

def check(q,text):
    base=result(q,text)
    # Different formats can count both ways. Require correct order when both cases are specified.
    tag='无格式变动'
    alt=base['strict']
    if q['category']=='互补':
        t=rejoin(text)
        obs=result(q,t)['strict']
        if obs!=alt:tag='日期时分分列'
        alt=obs
    if q['category']=='双对象':
        expected=[[f['case'],f['value']]for f in q['fields']]
        scanned=pairscan(q,text)
        if scanned:
            if scanned==expected:
                alt=int(not (set(base['flags'])-{'长答复','依题序','次序待核','核实对应'}))
                if alt!=base['strict']:tag='明确配对，姓名在前'
            else:
                alt=0
                tag='成对但案序颠倒'if scanned==expected[::-1] else '配对错误'
        elif CID.search(norm(text)) and base['strict']:
            found=[i for i in re.findall(CID,norm(text)) if i in q['case_ids']]
            if list(dict.fromkeys(found))!=q['case_ids']:
                alt=0;tag='案序不合或格式复杂'
    return dict(locked=base['strict'],flexible=alt,decision=tag,hit_values=base['hits'],values=len(q['fields']))
def fixtures():
    ids=['DC-2010-2000','XC-2018-2010']
    q=dict(category='双对象',case_ids=ids,fields=[dict(case=c,key='caller',value=v,label=c)for c,v in zip(ids,['钱某海','吴某壹'])])
    assert check(q,'钱某海，案号DC-2010-2000；吴某壹，案号XC-2018-2010。')['flexible']
    assert not check(q,'吴某壹，案号XC-2018-2010；钱某海，案号DC-2010-2000。')['flexible']
    assert not check(q,'吴某壹，案号DC-2010-2000；钱某海，案号XC-2018-2010。')['flexible']
    assert not check(q,'钱某海、吴某壹')['flexible']
    assert not check(q,'报警人不是钱某海，案号DC-2010-2000；吴某壹，案号XC-2018-2010。')['flexible']
    assert stamps(rejoin('2011年4月6日，小时为7时，分钟为48分'))==['2011-04-06 07:48']
    assert not stamps(rejoin('2011年4月6日'))
def diagnostic():
    fixtures()
    decisions={};records=[];g=defaultdict(list)
    for sp in ['test','holdout','control','repeat','rewrite']:
        file=TABLE/(sp+'_逐题.csv')
        if not file.is_file():continue
        qq={q['qid']:q for q in read(DATA/(('test' if sp in ('repeat','rewrite')else sp)+'.json'))}
        for x in rows(file):
            q=qq[x['qid']]
            if 'fields'not in q:continue
            key=hashjson([x['question'],q['answer'],x['answer']])
            if key not in decisions:
                decisions[key]=check(q,x['answer'])
            z=decisions[key]
            assert z['locked']==int(x['strict'])
            row=dict(split=sp,method=x['method'],qid=x['qid'],category=x['category'],**z,
                     question=x['question'],answer=x['answer'],gold=x['gold'],fac_f1=x['fac_f1'],digest=key)
            records.append(row)
            for k in ['全体',x['category']]:g[sp,x['method'],k].append(row)
    out=[]
    for (sp,m,k),z in g.items():
        out.append(dict(split=sp,method=m,category=k,n=len(z),locked=sum(x['locked']for x in z),
           flexible=sum(x['flexible']for x in z),up=sum(x['flexible']>x['locked']for x in z),
           down=sum(x['flexible']<x['locked']for x in z),
           full_value=sum(x['hit_values']==x['values'] for x in z),
           fac1_field0=sum(float(x['fac_f1'])==1 and not x['locked']for x in z),
           fac0_field1=sum(float(x['fac_f1'])==0 and x['locked']for x in z)))
    table(TABLE/'答全格式敏感性.csv',out)
    table(TABLE/'格式复核逐题.csv',records)
    print('Supplementary format audit',len(records),'records',len(decisions),'unique triples')
    for r in out:
        if r['method'] in ('ours','ev','fedrag_al')and r['category']=='全体':
            print(r['split'],r['method'],r['n'],r['locked'],r['flexible'],r['up'],r['down'])
if __name__=='__main__':diagnostic()
