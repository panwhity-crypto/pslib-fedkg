"""Question construction only. Never imports model responses or performance data."""
from paths320 import *
from collections import defaultdict, Counter
from itertools import product
from datetime import datetime,timedelta
import random,re,unicodedata

SEED=121747
NIDS=['N1','N2','N3','N4','N5']
K=['资料信息提取','法律条文匹配','关联资料查询','图文证据互证','关联汇总','互补','依赖','双对象']
REG='《云川市公安机关治安与刑事案件分类办理规范（试行）》'
# Fictional regulation in the supplied library only.
ART={'盗窃电动车':(12,2000),'入室盗窃':(13,0),'扒窃':(14,0),'电信网络诈骗':(21,3000),'非法收购废旧金属':(51,5000)}
# Texts describe fictional cases. Each group has a distinct catalogue descriptor.
METHODS={
'盗窃电动车':['将停在商铺外的电动车推离现场','以挪车为由骑走电动车','从小区车棚盗走未锁的电动车','冒领临时寄存的电动车','趁车主进店时推走电动车','冒充车主亲友取走电动车','趁夜盗走停在路边的电动自行车','将他人电动车装上货车运走'],
'扒窃':['在早班车上扒走衣袋内的手机','借候车人群拥挤掏走钱包','在夜市扒窃顾客随身财物','在地铁站扒窃旅客背包内的物品','在商场扶梯上扒走顾客手机','在景区入口扒走随身钱包','在排队购物时扒走手机','在拥挤的电车上扒窃现金','趁乘客下车时扒走钱包'],
'电信网络诈骗':['冒充物流人员谎称需要理赔','以虚假招聘收取押金','冒用同事身份索借款项','发布虚假的演出票转让信息','以虚构的退费通知诱骗转账','以发放助学金为由收取手续费','冒充房东收取租房定金','谎称中奖索要预缴费用','冒充代购人员骗取预付款'],
'入室盗窃':['进入无人看守的住宅盗取首饰','潜入公寓盗取现金','夜间进入住户室内窃取电脑','冒充维修人员入户盗取财物','进入临街民居窃取相机','趁住户出门入室盗窃现金','进入出租屋盗取手机','入户盗走抽屉里的首饰','进入居民家中盗取随身物品'],
'非法收购废旧金属':['无证收购生产性废旧钢材','违规购入来源不明的废旧铁路器材','私下收购报废输电导线','在流动摊点违规收购废旧生产设备','以旧物置换方式非法收购工业废铜']}
LOC=['沿河路口','住宅区','商业街','公交站附近','新村','市场附近','广场附近','商住区']
LEADS=['核对编号{}的材料。','我在查{}，','请翻检{}这份记录，','查阅案例{}。','请按{}检索，','我需要为{}做一张资料卡。','关于{}这起警情，','请帮我核实{}的记载。']
def pool(items,r):
    items=sorted(set(items));r.shuffle(items);return items

def inherited():
    return PUBLIC/'work'/'独立补测'/'任务'

def source():
    d=inherited()
    if not (d/'test_docs.json').exists():raise RuntimeError('Run supplement/reproduce.py first')
    docs={n:read(BASE/n/'docs.json') for n in NIDS}
    roles={'dev':read(BASE/'questions.json')+read(BASE/'questions_agg_dev.json'),
           'route':read(BASE/'questions_devdesc3.json'),
           'dev_cross':read(d/'dev_questions.json'),'validation':read(d/'validation_questions.json')}
    return docs,roles

def cases(q,bydoc):
    ids=set(re.findall(r'(?:XC|DC)-20\d\d-\d{4}',str(q)))
    ids.update(bydoc[doc] for doc in q.get('evidence_docs',[]) if doc in bydoc)
    return ids

def regular(r,people,docs,used):
    groups=[]
    for typ,names in METHODS.items():
        for name in names:groups.append((typ,name))
    r.shuffle(groups)
    assert len(groups)==40
    result=[]
    # Each list question uses one of three independently specified inclusion rules.
    forms=pool(range(40),r)
    years=[2022,2025]
    roads=pool((x+y+z for x,y,z in product('榆槐榕梧榛桐栖沐宜芦','津和澜沙坞屿涧岸','巷路街') if x+y+z not in used),r)
    numbers=pool(range(1020,9980),r)
    docs_index={x['title']:x['doc_id'] for x in docs['N4']}
    catalogue=[]
    prior_amounts=set()
    def add(n,cid,dt,title,body):
        did=n+'-REG-'+str(len(docs[n])+1).zfill(4)
        docs[n].append(dict(doc_id=did,node=n,title=cid+title,type=dt,text=body,images=[]))
        return did
    def item(cat,i,query,answer,src,attributes,cs,block):
        result.append(dict(qid=f'R{cat+1}{i+1:03}',category=K[cat],question=query,answer=answer,
                       evidence_docs=src,nodes=sorted({d[:2] for d in src}),details=attributes,
                       case_ids=cs,cluster=block,origin='new_regular',split='test'))
    legal_templates=[
        '请按{reg}列出本案应适用的条号、案由、涉案金额及相应处理方式。',
        '本案在{reg}里对应哪一条？请注明所查案由、金额和处理结论。',
        '参照{reg}编写索引，需要案由、财物价值、适用条文编号和处理意见。',
        '请先确认本案性质及数额，再据{reg}写出条号和处置结果。',
        '对照{reg}，这起警情属于哪类行为，金额多少，应援引第几条并如何办理？']
    linked=['请查明犯罪嫌疑人的姓名，再列出此人涉及的其余案例编号和共同的作案手法。',
       '教学资料里提到的嫌疑人叫什么？请把他涉及的其他警情案号和几案共同手法一并摘出。',
       '需要核实嫌疑人是谁、同一人涉及的其他案件编号以及这组案件在作案方式上的共同点。',
       '哪名嫌疑人和本案有关？他另涉的案件编号分别是什么？这些案件采用了什么相同手法？',
       '以本案嫌疑人为线索查找关联案例，注明该人姓名、其他案号及各案共有的作案手法。']
    direct=[
       ('amount','接报时登记的财物价值和报警人姓名分别是什么？'),
       ('time','请抄下接报的日期、具体时分和地点，地点请写到地标。'),
       ('officer','摘录承办民警的姓名，以及记录中描述的作案方式。'),
       ('time','接报时间和事发地点如何登记？请保留年月日、时分和具体地标。'),
       ('officer','后续由谁负责跟进？还想了解记录中的具体作案手法。')]
    # Each block contains a series plus unrelated records, so a list cannot be solved by copying a series.
    for i,(typ,mo) in enumerate(groups):
        year=years[i%2]
        form='A' if forms[i]<12 else 'B' if forms[i]<25 else 'C'
        suspect=people.pop(); road=roads.pop()
        dist=('海棠区','青浦区')[i%2]
        nser=2 if i%5==1 else 3
        nall=[3,4,3,5,3,4,3,6][i%8]
        group=[]
        for j in range(nall):
            is_series=j<nser
            n=r.choice(['N1','N2']) if j>=2 else ('N1' if (i+j)%2==0 else 'N2')
            office='东城分局' if n=='N1' else '西城分局'
            yr=year if form=='B' else r.choice(years)
            area=dist if form!='B' else r.choice(['海棠区','青浦区'])
            st=road if form=='A' or not j else roads.pop()
            cid=('DC' if n=='N1' else 'XC')+f'-{yr}-{numbers.pop()}'
            tm=datetime(yr,1,1)+timedelta(minutes=r.randrange(365*1440))
            date=f'{yr}年{tm.month}月{tm.day}日'
            stamp=date+f'{tm.hour}时{tm.minute:02d}分'
            reporter=people.pop(); agent=people.pop()
            amount=r.randrange(6,126)*50
            if typ in ('盗窃电动车','电信网络诈骗','非法收购废旧金属') and j==1:
                threshold=ART[typ][1]
                amount=threshold+r.choice([-750,-400,-200,0,300,850,1050])
            if j==1:
                while (typ,amount) in prior_amounts:amount+=10
                prior_amounts.add((typ,amount))
            who=suspect if is_series else people.pop()
            loc=area+st+r.choice(LOC)
            report=r.choice([
             f'{stamp}，{office}接到{reporter}报警。警情类别为{typ}，事发地点为{loc}。当事人反映涉案财物价值约{amount}元。记录的作案手法为{mo}。此案由民警{agent}跟进。',
             f'接报时间为{stamp}。报警人是{reporter}，{office}安排民警{agent}负责跟进。这起{typ}警情发生在{loc}，涉案金额约{amount}元。经初步了解，作案人采用的手法是{mo}。',
             f'{reporter}于{stamp}向{office}报警，称{loc}发生一起{typ}警情。涉案财物估价约{amount}元。值班记录写明作案方式为{mo}，负责跟进的民警为{agent}。'])
            aid=add(n,cid,'警情案例选编','警情案例',f'分局典型警情案例选编\n案例编号：{cid}。\n'+report+'\n本册记载接报时的情况，后续侦查情况另见教学案例。')
            note=r.choice([f'教学案例记载，犯罪嫌疑人为{who}。案件中的作案手法是{mo}。',
                           f'经核查，本案犯罪嫌疑人是{who}，此人以如下方式作案：{mo}。',
                           f'本篇选录了一起{typ}案例，涉案嫌疑人名为{who}。案情摘要所述作案手法为{mo}。'])
            bid=add('N3',cid,'侦查教学案例','侦查教学案例',f'学院侦查教学案例\n关联警情：{cid}。'+note+'\n本篇侧重介绍案件线索，接报信息请查分局选编。')
            group.append(dict(cid=cid,year=yr,dist=area,road=st,mo=mo,typ=typ,agent=agent,reporter=reporter,
                     who=who,date=date,time=stamp,amount=amount,loc=loc,report=aid,note=bid))
        catalogue.extend(group)
        block=f'B{i+1:02}'
        a,b,c=group[0],group[1],group[nser-1]
        def lead(g,offset):return LEADS[(i+offset)%8].format(g['cid'])
        mode,query=direct[i//8]
        if mode=='amount':attrs={'财物价值':str(a['amount'])+'元','报警人':a['reporter']}
        if mode=='time':attrs={'接报时间':a['time'],'事发地点':a['loc']}
        if mode=='officer':attrs={'民警':a['agent'],'作案手法':mo}
        item(0,i,lead(a,0)+query,'，'.join(k+'为'+v for k,v in attrs.items())+'。',[a['report']],attrs,[a['cid']],block)
        art,lim=ART[typ]
        decision='按刑事案件立案侦查' if b['amount']>=lim else '处五日以上'+('十日' if art==51 else '十五日')+'以下拘留'
        clause=REG+f'第{art}条'
        item(1,i,lead(b,3)+legal_templates[i//8].format(reg=REG),
             f"案由为{typ}，涉案价值约{b['amount']}元，适用第{art}条，应{decision}。",
             [b['report'],docs_index[clause]],{'案由':typ,'金额':str(b['amount'])+'元','条号':f'第{art}条','处理':decision},[b['cid']],block)
        other=[e['cid'] for e in group[:nser] if e!=c]
        item(2,i,lead(c,5)+linked[i//8],f"犯罪嫌疑人为{suspect}，还涉及{'、'.join(other)}，共同作案手法为{mo}。",
             [e['note'] for e in group[:nser]],{'嫌疑人':suspect,'其他案号':other,'手法':mo},[e['cid'] for e in group[:nser]],block)
        target={'A':f'{dist}{road}的{typ}','B':f'{year}年作案手法为“{mo}”的','C':f'{dist}以“{mo}”方式作案的'}[form]
        order=sorted(group,key=lambda e:e['cid'])
        attr={'A':'损失金额','B':'事发地点（区及街道）','C':'接报日期（年月日）'}[form]
        content={e['cid']:{'A':str(e['amount'])+'元','B':e['dist']+e['road'],'C':e['date']}[form] for e in order}
        start=['请为专题目录汇集','请列全','我需要一份清单，范围是','请逐条检索','想核实选编收录了哪些'][i//8]
        end=['请把每个编号和相应的{}列在一起。','分别给出案号和{}。','逐案登记编号、{}。','请一一列出各案编号及{}。','按案号列明{}。','请列出完整案号及对应的{}。','按编号和{}两栏整理。','需逐案摘录案号及{}。'][i%8]
        item(4,i,start+target+'案例。'+end.format(attr),f'共{len(order)}起：'+'；'.join(k+'，'+attr+'为'+v for k,v in content.items())+'。',
              [e['report'] for e in order],content,list(content),block)
    # Check lists and identities against the entire new corpus, not just the row used to write the question.
    for q in result:
        anchor=next(c for c in catalogue if c['cid']==q['case_ids'][0])
        if q['category']==K[2]:
            assert {x['cid']for x in catalogue if x['who']==anchor['who']}==set(q['case_ids'])
        if q['category']==K[4]:
            keys=('year','mo') if '事发地点' in q['question'] else ('dist','mo') if '接报日期' in q['question'] else ('dist','road','typ')
            assert {x['cid']for x in catalogue if all(x[k]==anchor[k] for k in keys)}==set(q['case_ids'])
    return result,catalogue


def images(eligible,lookup,r):
    result=[]
    counts=Counter()
    other={
    '车牌号':['监控图中能读到的车牌号是多少？请同时核对本案报警人叫什么。','我想对读附图和接报记录，分别摘录车牌与报警人姓名。'],
    '嫌疑车辆':['案内的跟进民警叫什么？还请核对监控图上车辆的颜色和车型。','请合查正文及图像，说明嫌疑车辆的颜色、种类，以及承办民警姓名。'],
    '可疑人员衣着':['请据附图写明人物着装和监控点位，再从文字记录中摘出接报年月日。','接报日期是哪一天？另请查图上监控点的具体位置及可疑人员所穿衣物。'],
    '嫌疑人':['教学案例里嫌疑人是谁？证物图片中写了什么物品名称和编号？']}
    def image_item(c,src,query,attrs,hidden):
        did=c[src];d=lookup[did]
        assert len(d['images'])==1 and hidden not in d['text'] and hidden not in query
        i=len(result)
        name=next(iter(attrs))
        j=counts[name]
        counts[name]+=1
        if j%3:query=other[name][(j%3-1)%len(other[name])]
        if name=='嫌疑人' and j==2:query='请对照证物照片和教学案例，抄下物品编号、物名与犯罪嫌疑人姓名。'
        result.append(dict(qid=f'R4{i+1:03}',category=K[3],question=LEADS[(j//3)%8].format(c['cid'])+query,
             answer='，'.join(k+'为'+v for k,v in attrs.items())+'。',evidence_docs=[did],
             nodes=[did[:2]],details=attrs,case_ids=[c['cid']],cluster=c['cid'],origin='unseen_image_case',
             image=d['images'][0]['path'],image_only=hidden,split='test'))
    r.shuffle(eligible)
    for c in eligible:
        if c['series'] is not None: continue
        if c['img_scene']:
            day=f"{c['y']}年{c['m']}月{c['d']}日"
            if c['plate']:
                image_item(c,'doc_alert','请把监控附图上的车牌号与正文登记的报警人姓名一并列出。',
                           {'车牌号':c['plate'],'报警人':c['victim']},c['plate'])
                image_item(c,'doc_alert','附图里的嫌疑车辆是什么颜色、哪一类车？正文由哪位民警跟进？',
                           {'嫌疑车辆':c['vcolor']+c['vtype'],'跟进民警':c['officer']},c['vcolor']+c['vtype'])
            else:
                image_item(c,'doc_alert','请对照选编正文和监控图，记录可疑人员的衣着、接报日期（年月日）及监控点位。',
                           {'可疑人员衣着':c['cloth'],'接报日期':day,'监控点位':c['street']+c['lm']},c['cloth'])
        if lookup.get(c.get('doc_case'),{}).get('images'):
            image_item(c,'doc_case','请从教学案例和证物照片核实嫌疑人姓名、证物编号和物品名称。',
                       {'嫌疑人':c['suspect'],'证物编号':c['evid'],'名称':c['evid_item']},c['evid'])
    assert len(result)==40
    return result

def canon(s):
    t=unicodedata.normalize('NFKC',s).lower()
    t=re.sub(r'(?:[a-z]{1,6}-)?\d+(?:-\d+)*','数',t)
    t=re.sub(r'[\u3400-\u9fff]某[\u3400-\u9fff]','代名',t)
    t=re.sub('《[^》]*》','题名',t)
    t=re.sub('[“「][^”」]*[”」]','短语',t)
    return re.sub(r'\W+','',t)

def holdout(r,people,docs,used):
    # New independent cases, with library assignment unrelated to the prefix.
    fresh=[]
    ids=pool(range(1000,9999),r)
    times=pool(range(365*1440),r)
    titles=pool((x+y for x,y in product('晨夕棠澄柏茉远榆蓉榕','舟渡丘湾畔堤岚屏坪堡')),r)
    cats=pool(range(100000,999999),r)
    def make(nid,kind,title,body):
        did=nid+'-EXT-'+str(len(docs[nid])+1).zfill(4)
        docs[nid].append(dict(doc_id=did,node=nid,type=kind,title=title,images=[],
         text=title+'\n本册供案例检索课程查阅。馆员对照纸本资料复核编号后，按专题编入联合目录。\n'+body+
              '\n本卷仅收录节选，未收录的其他材料可由读者通过联合参考咨询另行查证。'))
        return did
    def new_case(order):
        while True:
            cid=r.choice(['DC-','XC-'])+'2026-'+str(ids.pop())
            if cid not in used and cid not in reserved:break
        reserved.add(cid)
        tm=datetime(2026,1,1)+timedelta(minutes=times.pop())
        while tm.strftime('%Y-%m-%d') in exclude or f'{tm.month}月{tm.day}日{tm.hour}时{tm.minute:02d}分' in used:
            tm=datetime(2026,1,1)+timedelta(minutes=times.pop())
        stamp=f'2026年{tm.month}月{tm.day}日{tm.hour}时{tm.minute:02d}分'
        name='《'+titles.pop()+'馆藏归档细则》'
        code='DA-'+str(cats.pop())
        while code in used:code='DA-'+str(cats.pop())
        caller=people.pop();suspect=people.pop()
        a=make(order[0],'警情案例选编',cid+'警情登记摘录',
               f'{cid}。值班员于{stamp}接到{caller}的报警，记录事由为物品遗失。')
        b=make(order[1],'侦查教学案例',cid+'教学案例选读',
               f'{cid}。据侦查教学案例所载，犯罪嫌疑人是{suspect}。入编时所依据的文件为{name}。')
        c=make(order[2],'规范性文件',name,
               name+f'第二款规定，教学资料著录所用的归档分类号为{code}。')
        return dict(cid=cid,caller=(caller,a),suspect=(suspect,b),time=(stamp,a),title=(name,b),code=(code,c))
    reserved=set()
    exclude=set()
    for cat in range(3):
        for j in range(8):
            order=r.sample(NIDS,5)
            a=new_case(order)
            b=new_case(order[1:]+order[:1]) if cat==2 else None
            def fld(case,k,label):
                v,d=case[k]
                return dict(key=k,label=label,value=v,node=d[:2],doc=d,case=case['cid'])
            if cat==0:
                text=['我想知道嫌疑人的姓名，并核对报案时间，日期与时分都要。','报了警的具体时间和嫌疑人姓名请一并摘出，时间写到分。'][j%2]
                fields=[fld(a,'time','报警时间'),fld(a,'suspect','犯罪嫌疑人')]
            elif cat==1:
                text=['请核查谁报警、谁是嫌疑人，以及入编时引用的文件全称和其中规定的分类号。','我需要报警人和嫌疑人的姓名；请另查教学案例据以入编的细则叫什么，依其规定应当填什么归档分类号？'][j%2]
                fields=[fld(a,'caller','报警人'),fld(a,'suspect','犯罪嫌疑人'),fld(a,'title','归档细则'),fld(a,'code','归档分类号')]
            else:
                text=f"还要查{b['cid']}。请按这两个案号的先后次序，列出各自的报警人姓名和案号。"
                fields=[fld(z,'caller',z['cid']+'报警人') for z in [a,b]]
            q=LEADS[j].format(a['cid'])+text
            fresh.append(dict(qid=f'H{cat+1}{j+1:03}',category=K[5+cat],question=q,
                   answer='，'.join(e['label']+'为'+e['value']for e in fields)+'。',fields=fields,
                   case_ids=[a['cid']]+([b['cid']] if b else []),nodes=sorted({e['node']for e in fields}),
                   cluster=a['cid'],split='holdout',origin='new_layout'))
    return fresh

def bind(q):
    # Same wording for every arm; the original prompt is retained for sensitivity reports.
    if q['category']=='双对象':
        q['previous_question']=q['question']
        q['question']+='每个姓名前请保留对应的完整案号。'
    return q

def make():
    init()
    docs,roles=source()
    r=random.Random(SEED)
    world=read(BASE/'world.json')['cases']
    lookup={d['doc_id']:d for v in docs.values()for d in v}
    bydoc={d:c['cid'] for c in world for d in [c['doc_alert'],c.get('doc_case')] if d}
    seen=set().union(*(cases(x,bydoc) for z in roles.values()for x in z))
    eligible=[c for c in world if c['cid'] not in seen]
    old=[x for x in read(BASE/'questions_test6.json') if x['category']!='跨节点协同查询']
    orig=read(inherited()/'test_questions.json')
    for split in ['dev','validation','test']:
        for n,ls in read(inherited()/(split+'_docs.json')).items():
            docs[n].extend(ls)
    used=str(docs)+str(roles)+str(world)+str(old)
    people=pool((a+'某'+b for a,b in product('韩林宋陈吴沈周徐冯蒋苏唐任汪卢冉陆梁姜彭范傅杜康黄安乔潘施石殷方邵聂向曹董魏罗高姚谭章冷童张毛钟黎夏白叶景李赵孙郑齐胡',
          '东山西晖辰霖溪桥迪青文清秋夏宁建林万琪岩果铭逸信金朗江圆蕾吉乐玉芹灵芳羽晴楚宇寒峰梅荣南嘉宏志群若玲轩茵平川宁湖珊薇兰正友杰德瑞娟阳凯萍荣倩博光雨娜晨旭磊思欢')
          if a+'某'+b not in used and a!=b),r)
    regs,catalogue=regular(r,people,docs,used)
    regs.extend(images(eligible,lookup,r))
    regs.sort(key=lambda x:x['qid'])
    ext=holdout(r,people,docs,used)
    for q in orig:
        bind(q)
        q.update(origin='R11_diagnostic',cluster=q['case_ids'][0])
    test=regs+[x for x in orig if x['category']!='普通']
    ctrl=[dict(x,split='control') for x in orig if x['category']=='普通']
    dev=[]
    # Historical exemplars are reserved for development only; never used as negative controls.
    for c in ['案件信息提取','法律条文匹配','案情关联分析','图文证据互证','关联汇总']:
        for q in [q for q in roles['dev'] if q['category']==c][:4]:
            dev.append(dict(q,split='dev',origin='legacy_dev'))
    for q in roles['dev_cross']:dev.append(bind(dict(q)))
    val=[bind(dict(x))for x in roles['validation']]
    assert Counter(q['category']for q in test)==Counter({k:40 for k in K})
    assert len({q['qid']for q in test+ctrl+ext+dev+val})==len(test+ctrl+ext+dev+val)
    tests=test+ctrl+ext
    inventory=[]
    for name,ls in roles.items():
        exact={x['question'] for x in ls}
        answers={re.sub(r'\W','',x['answer'])for x in ls}
        templates={canon(x['question']) for x in ls}
        objects=set().union(*(cases(q,bydoc)for q in ls))
        for lab,z in [('old200',old),('regular',regs),('cross',test[200:]),('control',ctrl),('independent',ext)]:
            item=dict(training=name,group=lab,n=len(z),identical=sum(q['question']in exact for q in z),
             normalized=sum(canon(q['question'])in templates for q in z),
             same_answer=sum(re.sub(r'\W','',q['answer']) in answers for q in z),
             same_case=sum(bool(cases(q,bydoc)&objects)for q in z))
            inventory.append(item)
            if lab!='old200':assert not any(list(item.values())[3:]),item
    assert len({canon(q['question']) for q in test})==len({q['answer']for q in test})==320
    print('Split audit',inventory[:5])
    # Cross-library test evidence is checked against all five libraries, including all new background.
    alltext={n:'\n'.join(x['title']+'\n'+x['text'] for x in ls) for n,ls in docs.items()}
    refs={d['doc_id']:d for v in docs.values()for d in v}
    assert len(refs)==sum(map(len,docs.values()))
    trace=[]
    for q in test[200:]+ext+ctrl+val+[x for x in dev if 'fields'in x]:
        for e in q['fields']:
            owner=e['node'];v=e['value'];doc=refs[e['doc']]
            assert v in doc['text'] and v not in q['question'] and doc['node']==owner
            holders=sorted(n for n,t in alltext.items() if v in t)
            if e['key']!='title':assert holders==[owner],(q['qid'],e['key'],holders)
            trace.append(dict(qid=q['qid'],label=e['label'],value=v,node=owner,doc=e['doc'],
                 holders='|'.join(holders),offset=doc['text'].index(v),required=len(holders)==1))
        assert set(q['nodes'])=={e['node']for e in q['fields']if e['key']!='title'}
        if q['category']=='依赖':
            assert q['case_ids'][0] not in alltext[q['fields'][-1]['node']]
    for n in NIDS:r.shuffle(docs[n])
    for name,z in [('test',test),('control',ctrl),('holdout',ext),('dev',dev),('validation',val),
                   ('docs',docs),('new_cases',catalogue),('router',roles['dev']+roles['route'])]:
        write(DATA/(name+'.json'),z)
    table(TABLE/'开发与测试交叉.csv',inventory)
    table(TABLE/'跨馆字段出处.csv',trace)
    print('questions',Counter(q['category']for q in test),'docs', {n:len(v)for n,v in docs.items()})
    print('legacy unused',len(eligible),'image cases',len({q['cluster']for q in regs if 'image'in q}))
    print('template count',len({canon(q['question'])for q in test}),'distinct gold',len({q['answer']for q in test}))
    write(DATA/'manifest.json',{p.name:sha(p) for p in sorted(DATA.glob('*.json')) if p.name!='manifest.json'})

if __name__=='__main__':make()
