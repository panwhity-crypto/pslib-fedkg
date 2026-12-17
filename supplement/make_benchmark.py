"""Create a predetermined, synthetic, text-only cross-library extension to PSLib-QA."""
from datetime import datetime,timedelta
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
from collections import Counter,defaultdict
from itertools import product

from replay import WORK, PACKAGE, OUT, PUBLIC, read, dump, csvout, hashjson

NEW=PACKAGE/"独立补测"
ROOT=PUBLIC/"data"/"sd3"
TYPES=["互补","依赖","双对象","普通"]
DATA=NEW/"任务"
SEED=47
PAGES=[
"编目说明采用分层著录方式。题名和卷次按原件登记，正文中的人名保留原有写法。重印本沿用初版页码，增补的题名索引另计页数。",
"资料室将期刊增刊和单行本分别著录。期刊按出版年月排架，单行本依专题归类。合订前由编目人员核对书脊题名与封面题名。两者有异时在附注项说明。",
"本卷系内部教学用的虚构案例材料。编者按照馆藏体例整理原有记录，保留当时记录中的时间精度。附录供读者查阅不同年度的同类材料。",
"文献著录中出现的地名以原登记表为准。遇到街道名称变更的情况，目录中的规范用名与原文异名相互参照。索引由本馆资料人员按季度维护。",
"读者可按题名或案例编号检索本卷。在查阅专门术语时，可结合卷后索引和教学参考资料查看。目录中的页码对应纸本位置。",
"专题资料按年度整理。旧版与修订版分别保存，以便在课程讨论中对照材料来源。勘误表附在卷末，正文页码与初次装订时保持一致。",
"卷内条目的题名依资料来源拟定。对同一资料的多次著录，保留最初记录和变更说明。书名发生变更时，索引中增列原题名。",
"本册由馆员按专题选编，收录的条目可供联合参考咨询使用。装订前逐页核对正反面，页边的铅笔标记和订书签不纳入正文。",
"教学材料入藏前须检查纸张和印刷状况。装订破损的资料由本馆修复，封面残缺时参照版权页补记题名。修复记录单独保存。",
"中文题名按原有字形录入，异体字和繁简字另设检索入口。连续出版物中同名的篇目须核对卷次、期次和载体来源。",
"本册所列主题词用于联合目录的分类浏览。读者可依据出处说明核对原件，必要时向收藏该文献的资料室提出补充查询。",
"专题检索课使用本卷时，教师另配课堂讨论提纲。课程安排、学员笔记和课后点评分别归入教学资料，装订时独立编号。",
"目录记录以本卷确实收录的内容为准。编选说明、附录、参考篇目与正文分开编排。引用本卷时应注明资料来源及其版本。",
"卷首列出馆藏分布概况，卷末列出分册概览和相关文献。对于同题异版资料，馆员核对责任者和修订说明后分别编目。",
"本卷的索引条目经过两次校对。首次核对题名和责任者，第二次核对卷次及页码。印刷和装订时产生的差异另附说明。",
"阅读本册时可参考馆藏目录中的附注。原件缺页、复印件缺字以及装订次序的变化均按原貌记录。案例名称由资料提供单位拟定。",
"教学参考资料只摘录与本节相关的事项。各馆保存的文本详略不同，遇有时间和人物记录须依据相应条目核对。",
"编者将读者咨询中反复出现的术语整理成表，排列在正文之后。表内的术语解释以本卷用法为准，馆际检索时可查阅同义词索引。",
"馆内另存有排版清样、原件目录和修订记录。读者使用影印件时，可据扉页标出的卷次在本馆核查书目信息。",
"本册的页眉印有栏目名称，页脚印有卷次。与正文无关的装帧文字不作为著录依据，原件带有批注的部分单独注明。"
]
INTRO=["本册收录的典型案例按发生地区分类。","本节供案例教学与资料核对使用。","本条据资料室留存的原件选录整理。","本条为本年度典型警情案例的节录。"]
CASE_TYPES=["自行车失窃","商店财物失窃","快递包裹遗失后被冒领","停车场财物失窃","手机遗失后被冒领","图书遗失后被冒领","寄存物品失窃","文具店财物失窃"]
REPORTS=[
"{time}，{office}接到{caller}报警。报警人反映的事项为{issue}，地点在{area}。",
"报警人是{caller}。值班记录载明，{office}于{time}收到报警，事由为{area}发生{issue}。",
"接报记录载明，{area}发生{issue}。{caller}向{office}报警的时间为{time}。",
"{office}在{time}接到群众{caller}的报警，所报事项为{area}发生的{issue}。"
]
NOTES=[
"教学案例记载，本案涉及{issue}，经核实，犯罪嫌疑人为{suspect}。本篇选编时引用{title}，归档时依据该细则办理。",
"经核查，这起{issue}事件涉及的犯罪嫌疑人是{suspect}。本篇编入教学案例时，编者引用了{title}作为归档依据。",
"本案属于{issue}一类。案中确认的犯罪嫌疑人名为{suspect}。教学案例的编者在归档说明中引用了{title}。",
"本案例所述的犯罪嫌疑人为{suspect}，事由是{issue}。本教学案例引用的归档细则为{title}。"
]
TERMS=[
"本细则规定，本系列教学案例统一使用归档分类号{code}。各年度分册另记卷次，分类号沿用本条规定。",
"凡依本细则入藏的教学案例，其归档分类号均为{code}。卷内篇名索引单独编制。",
"本系列教学案例的归档分类号定为{code}。有修订说明的版本仍按照本细则登记。",
"教学案例归档时应当在目录中登记分类号。本细则指定的归档分类号是{code}。"
]
A_ASK=["报警人是在什么时间报的警？请写出年月日和时分。","请核实报警时间，精确到分钟并列出日期。","接警记录中的报警时间是哪一天几点几分？","报警发生在哪年哪月哪日、几点几分？","请查明报警的完整日期与具体时分。","报警的年月日、小时和分钟分别是多少？","请抄录报警日期和时间，保留到分钟。","报警时间具体到哪一天、几点几分？"]
A_NEXT=["教学案例记载的犯罪嫌疑人是谁？","还要查明该案嫌疑人的姓名。","请同时写出犯罪嫌疑人姓名。","另请从教学案例中查出嫌疑人的姓名。","并请列明案中认定的犯罪嫌疑人。"]
B_ASK=["谁报了警，犯罪嫌疑人又是谁？","请查出报警人和犯罪嫌疑人的姓名。","报案人、嫌疑人分别叫什么名字？","请分别核对报警人姓名、犯罪嫌疑人姓名。","我想查明谁是报警人，谁是犯罪嫌疑人。","请列明本案的报警人与嫌疑人各是谁。","需要报警人的姓名，也需要嫌疑人的姓名。","请给出报案者的姓名和嫌疑人的姓名。"]
B_NEXT=["教学案例引用了哪份归档细则？该细则规定的归档分类号是什么？","另请列出教学案例所引归档细则的全名，并按这份细则查出归档分类号。","教学案例所依据的归档细则叫什么？请查该细则给出的归档分类号。","还需要教学案例引用的归档细则题名，以及这份细则指定的归档分类号。","请从教学案例查出所引归档细则的名称，再依该细则核实归档分类号。"]
C_ASK=["{a}和{b}这两起警情","案号为{a}、{b}的两案","{a}与{b}两份警情记录","警情{a}及警情{b}","编号{a}和编号{b}对应的两个案例","选编中的{a}、{b}两案","案例{a}与案例{b}","关于{a}和{b}"]
C_NEXT=["请分别查出报警人，按以上案号的顺序写出两人的姓名。","各是谁报警的？请按所列顺序逐案回答。","请核对两名报警人的姓名，按提问先后列明。","两案报警人分别叫什么？请依次作答。","请将每个编号与报警人姓名对应，按原顺序列出。"]
D_PREFIX=["查阅{a}时，","关于编号{a}，","请核对{a}这条记录，","查看案例{a}，","按案号{a}检索，","请调阅{a}的资料，"]
D_NEXT=["{role}的姓名是什么？","请说明谁是{role}。","记录中写明的{role}是谁？","能否给出该案{role}的名字？"]
PREFIX=["请查阅案例{a}。","关于{a}，","按案例编号{a}检索。","我想核实{a}的记录。","查一下{a}。"]
DEV=[
"记录{a}中何时报警（写全日期和时分），谁是嫌疑人？",
"给出{a}的报警人、嫌疑人及教学案例所引归档细则名，再按该细则找出归档分类号。",
"依{a}、{b}两案的次序，逐一列出其报警人的姓名。",
"编号{a}的{role}叫什么？"]
PARA=[
"{a}的教学案例把谁列作犯罪嫌疑人？还请把该案报警的年月日及时分一并告诉我。",
"请写出{a}的教学案例引用的归档细则名和细则指定的归档分类号，另列该案的报警人及嫌疑人。",
"按顺序分别写出这两案中报警者的姓名。第一案是{a}，第二案是{b}。",
"请查阅资料，指出{a}的{role}。"]
def normalized(text):
    s=unicodedata.normalize("NFKC",text)
    s=re.sub(r"[DX]C-\d{4}-\d+","案号",s)
    return re.sub(r"\W+","",re.sub(r"\d+","数",s))

def uniqpool(values,rng):
    items=list(dict.fromkeys(values))
    rng.shuffle(items)
    return items

def create():
    DATA.mkdir(exist_ok=True,parents=True)
    rng=random.Random(SEED)
    known_docs=[doc for p in sorted(ROOT.glob("N?/docs.json")) for doc in read(p)]
    oldqs=[q for p in sorted(ROOT.glob("questions*.json")) for q in read(p)]
    oldtext=json.dumps(known_docs+oldqs+[read(ROOT/"world.json")],ensure_ascii=False)
    surnames="赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦许何吕施张孔曹严华金魏陶姜谢邹苏潘范彭鲁韦马方俞任袁柳史唐薛雷贺罗郝安傅齐顾孟黄宋梁杜阮林高夏蔡田胡钟徐邓洪石崔廖陆郭温余丁叶程汪董邵萧江白龙谭易万卢庄邱熊任乔凌莫翁"
    last="林若峰荣丹静安佳明辰月远伟妍宁清平杰浩影彦舒凡云涛文松嘉然琪青雪晓燕博星宏桐航瑜冬翔雅玥德宇淳睿毅凯昭涵庭岚成川森圆乐扬锦轩梅辉玉光竹菲源柳春杰磊文如悦哲瑶旭秋蓝珊思兰曼健书新嘉俊云南华"
    persons=uniqpool((a+"某"+b for a,b in product(surnames,last) if a+"某"+b not in oldtext and a!=b),rng)
    names=uniqpool((a+b for a,b in product("松竹雨云南北青静小明清银白翠红碧石金杨柳天星西东海林锦文丽环长新春秋南梧紫橙", "岭桥湖浜川山河城港原湾溪泉园路谷塘台峰林江洲海岩坡沙浦村苑冈池坝庄") if a!=b),rng)
    nums={n:uniqpool(range(1000,10000),rng) for n in ["N1","N2"]}
    codes=uniqpool(range(100000,999999),rng)
    minutes=uniqpool(range(365*24*60),rng)
    outputs=[]
    manifest=[]
    allmeta=[]
    evidence=[]
    questionnaire=set()
    # Different cases, authors, reference works and assigned codes in every stratum.
    for split,sizes in [("dev",[4,4,4,4]),("validation",[2,2,2,2]),("test",[40,40,40,24])]:
        docs=defaultdict(list)
        cases=[]
        qs=[]
        def paragraph():
            return "".join(rng.sample(PAGES,4))
        def add(node,kind,title,body):
            index=len(docs[node])+1
            docid=f"{node}-{split.upper()}-{index:04}"
            # Uniform sections place the specific record near the start, middle or end.
            content=[paragraph(),paragraph(),paragraph()]
            content.insert(rng.randrange(4),body)
            intro=rng.choice(INTRO)
            if node=="N4":
                intro="本细则供专题教学案例编目使用。"
            text=title+"\n"+intro+"\n\n"+"\n\n".join(content)
            doc=dict(doc_id=docid,node=node,type=kind,title=title,text=text,images=[])
            assert len(text)<1199
            docs[node].append(doc)
            return docid
        def case(owner):
            dc=owner=="N1"
            cid=("DC" if dc else "XC")+f"-2026-{nums[owner].pop()}"
            dt=datetime(2026,1,1)+timedelta(minutes=minutes.pop())
            title="《"+names.pop()+"专题教学案例归档细则》"
            v=dict(cid=cid,owner=owner,time=f"{dt.year}年{dt.month}月{dt.day}日{dt.hour}时{dt.minute:02}分",
                   caller=persons.pop(),suspect=persons.pop(),title=title,code=f"DA-{codes.pop()}",
                   issue=rng.choice(CASE_TYPES),area=names.pop()+"街",office="东城分局" if dc else "西城分局")
            v["report"]=add(owner,"警情案例选编",cid+"警情案例","案例编号为"+cid+"。"+rng.choice(REPORTS).format(**v))
            v["note"]=add("N3","侦查教学案例",cid+"侦查教学案例","案例编号为"+cid+"。"+rng.choice(NOTES).format(**v))
            v["rule"]=add("N4","规范性文件",title,title+"为本系列编目依据。"+rng.choice(TERMS).format(**v))
            assert all(v[k] not in oldtext for k in ("cid","time","caller","suspect","title","code"))
            cases.append(v)
            return v
        for kind,n in enumerate(sizes):
            order=list(range(n))
            rng.shuffle(order)
            for j,index in enumerate(order):
                owner=["N1","N2"][j%2]
                a=case(owner)
                b=case("N2" if owner=="N1" else "N1") if kind==2 else None
                role="报警人" if j%4 in (0,1) else "犯罪嫌疑人"
                v=dict(a=a["cid"],b=b["cid"] if b else "",role=role)
                if split!="test":
                    view=("查阅选编，","根据馆藏材料，","帮我核实，","核对记录，")[j] if split=="dev" else ("请代为核查，","据资料所载，")[j]
                    text=view+DEV[kind]
                elif kind==0:
                    text=PREFIX[index%5]+A_ASK[index//5]+A_NEXT[index%5]
                elif kind==1:
                    text=PREFIX[(index+3)%5]+B_ASK[index//5]+B_NEXT[index%5]
                elif kind==2:
                    text=C_ASK[index//5]+"，"+C_NEXT[index%5]
                else:
                    text=D_PREFIX[index//4]+D_NEXT[index%4]
                question=text.format(**v)
                norm=normalized(question)
                assert norm not in questionnaire and norm not in set(normalized(x["question"]) for x in oldqs)
                questionnaire.add(norm)
                fields=[]
                def field(label,key,case_obj,doc):
                    fields.append(dict(label=label,key=key,value=case_obj[key],doc=case_obj[doc],node=case_obj[doc][:2],
                                       case=case_obj["cid"]))
                if kind==0:
                    field("报警时间","time",a,"report")
                    field("犯罪嫌疑人","suspect",a,"note")
                elif kind==1:
                    field("报警人","caller",a,"report")
                    field("犯罪嫌疑人","suspect",a,"note")
                    field("归档细则","title",a,"note")
                    field("归档分类号","code",a,"rule")
                elif kind==2:
                    field(a["cid"]+"报警人","caller",a,"report")
                    field(b["cid"]+"报警人","caller",b,"report")
                elif role=="报警人":
                    field(role,"caller",a,"report")
                else:
                    field(role,"suspect",a,"note")
                qid=split.upper()[0]+str(kind+1)+f"{j+1:03}"
                qs.append(dict(qid=qid,split=split,category=TYPES[kind],question=question,
                               paraphrase=PARA[kind].format(**v),fields=fields,case_ids=[v["a"]]+([v["b"]] if b else []),
                               answer="，".join(x["label"]+"为"+x["value"] for x in fields)+"。",
                               nodes=sorted({x["node"] for x in fields}),owner=owner))
        # Shuffle the collection before indexing. Document labels are internal only.
        for node,arr in docs.items():
            rng.shuffle(arr)
        alltexts={n:"\n".join(d["title"]+"\n"+d["text"] for d in arr) for n,arr in docs.items()}
        doc_lookup={d["doc_id"]:d for arr in docs.values() for d in arr}
        for q in qs:
            pernode=defaultdict(set)
            for f in q["fields"]:
                val=f["value"]
                doc=doc_lookup[f["doc"]]
                holders=sorted(n for n,txt in alltexts.items() if val in txt)
                assert f["node"] in holders and val in doc["text"] and val not in q["question"]+q["paraphrase"]
                if f["key"]!="title":
                    assert holders==[f["node"]],(q["qid"],f,holders)
                for n in holders:
                    pernode[n].add(f["label"])
                i=doc["text"].index(val)
                evidence.append(dict(split=split,qid=q["qid"],kind=q["category"],label=f["label"],value=val,
                                     node=f["node"],doc=f["doc"],start=i,stop=i+len(val),holders="|".join(holders),
                                     source=doc["text"][max(0,i-37):i+len(val)+36].replace("\n"," ")))
            required={x["label"] for x in q["fields"]}
            for n in q["nodes"]:
                missing=required-set().union(*(v for k,v in pernode.items() if k!=n))
                assert missing
                manifest.append(dict(split=split,qid=q["qid"],kind=q["category"],removed=n,
                                     unavailable="|".join(sorted(missing)),max_available=max(map(len,pernode.values())),
                                     total=len(required)))
            if q["category"]!="普通":
                assert all(len(v)<len(required) for v in pernode.values())
            if q["category"]=="依赖":
                assert q["case_ids"][0] not in alltexts["N4"]
        dump(DATA/f"{split}_cases.json",cases)
        dump(DATA/f"{split}_docs.json",docs)
        dump(DATA/f"{split}_questions.json",qs)
        print(split,len(cases),len(qs),{n:len(d) for n,d in docs.items()},flush=True)
        allmeta.extend(qs)
    assert len(set(x for q in allmeta for x in q["case_ids"]))==sum(len(q["case_ids"]) for q in allmeta)
    assert len(set(v["value"] for q in allmeta for v in q["fields"]))==sum(len(q["fields"]) for q in allmeta)
    repeat_rng=random.Random(4701)
    sample=[]
    for kind in TYPES[:3]:
        for n in ("N1","N2"):
            pool=sorted(q["qid"] for q in allmeta if q["category"]==kind and q["owner"]==n and q["split"]=="test")
            sample.extend(repeat_rng.sample(pool,4))
    dump(DATA/"repeats.json",sorted(sample))
    csvout(NEW/"必要事实出处.csv",evidence)
    csvout(NEW/"逐馆移除核验.csv",manifest)
    csvout(NEW/"题目及标准答案.csv",[dict(题号=q["qid"],分组=q["split"],类别=q["category"],题目=q["question"],
          标准答案=q["answer"],必需馆="|".join(q["nodes"]),改写题=q["paraphrase"] if q["qid"] in sample else "") for q in allmeta])
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DATA.glob("*.json"))}
    dump(NEW/"数据冻结哈希.json",hashes)

if __name__=="__main__":
    create()
