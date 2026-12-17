"""Deterministic answer checking, independent of method names or development outcomes."""
from datetime import datetime
from pathlib import Path
import json
import re
import unicodedata
from collections import Counter
from itertools import combinations
from make_benchmark import DATA, NEW
from replay import read, dump

STAMP=re.compile(r"(?<!\d)(20\d{2})[年./-](\d{1,2})[月./-](\d{1,2})(?:日|号|T|,)?(?:的)?(?:凌晨|上午|中午|下午|晚上|晚间)?(\d{1,2})(?:时|点|:)(\d{1,2})(?:分)?(?!\d)")
ROLE=re.compile(r"报警人|报案人|报案者|报警者|嫌疑人|嫌犯|作案人")
CODE=re.compile(r"(?<![A-Z])DA-?(\d{6})(?!\d)")
CID=re.compile(r"[DX]C-\d{4}-\d{4}(?!\d)")
PERSON=re.compile(r"[\u4e00-\u9fff]某[\u4e00-\u9fff]")
TITLE=re.compile(r"《([^》]{2,60})》")
NEGATIVE=re.compile(r"不详|没有|未[能曾见提供说明载记找知给列明确查涉及]|无法|不清楚|无关|并非|不是|不足|不能|不含|不确定|或为|可能是|缺少|尚缺|不一致")

def norm(s):
    s=unicodedata.normalize("NFKC",s or "").upper()
    s=re.sub(r"\s|[*_]", "",s)
    s=re.sub(r"[—–－−‐‑]","-",s)
    return s.replace("时:","时").replace("点:","点")

def stamps(s):
    found=[]
    for m in STAMP.finditer(s):
        y,month,d,h,minute=map(int,m.groups())
        if ("下午" in m[0] or "晚上" in m[0] or "晚间" in m[0]) and 1<=h<=11:
            h+=12
        if "凌晨" in m[0] and h==12:
            h=0
        try:
            found.append(datetime(y,month,d,h,minute).strftime("%Y-%m-%d %H:%M"))
        except ValueError:
            found.append("invalid date")
    return found

def present(f,normalized):
    val=norm(f["value"])
    if f["key"]=="time":
        expected=stamps(val)
        assert len(expected)==1
        return expected[0] in stamps(normalized)
    if f["key"]=="code":
        return val.replace("DA-","") in CODE.findall(normalized)
    if f["key"]=="title":
        return val.strip("《》") in normalized
    return val in normalized

def match_pairs(text,fields,kind):
    if kind not in ("双对象","依赖"):
        return True,""
    a,b=fields[:2]
    first,second=a["value"],b["value"]
    if first not in text or second not in text:
        return False,"缺人名"
    ordered=text.find(first)<text.find(second)
    if kind=="双对象":
        markers=[(x.start(),x.group()) for x in CID.finditer(text)]
        keys=[a["case"],b["case"]]
    else:
        markers=[(x.start(),"caller" if x.group() in ("报警人","报警者","报案人","报案者") else "suspect") for x in ROLE.finditer(text)]
        keys=["caller","suspect"]
    direct=[]
    for value,key in zip([first,second],keys):
        before=[m for m in markers if m[0]<text.find(value)]
        if before:
            last=before[-1]
            if not any(other in text[last[0]:text.find(value)] for other in (first,second)):
                direct.append(last[1]==key)
    if len(direct)==2:
        return all(direct),"明确对应" if all(direct) else "对应冲突"
    return ordered,"依题序" if ordered else "次序待核"

def score(item,answer):
    t=norm(answer)
    fields=item["fields"]
    values=[present(f,t) for f in fields]
    reasons=[]
    labels=[]
    # The label is the requested relation. Mere co-occurrence of the two names is insufficient.
    matched,binding=match_pairs(t,fields,item["category"])
    if not all(values):
        reasons.append("字段缺失或错值")
    if not matched:
        reasons.append(binding)
    persons={f["value"] for f in fields if f["key"] in ("caller","suspect")}
    if set(PERSON.findall(t))-persons:
        labels.append("其他姓名")
    if set(CID.findall(t))-set(item["case_ids"]):
        labels.append("其他案号")
    expected_dates={v for f in fields if f["key"]=="time" for v in stamps(norm(f["value"]))}
    if set(stamps(t))-expected_dates:
        labels.append("其他时间")
    allowed_codes={f["value"][3:] for f in fields if f["key"]=="code"}
    if set(CODE.findall(t))-allowed_codes:
        labels.append("其他分类号")
    allowed_titles={f["value"].strip("《》") for f in fields if f["key"]=="title"}
    if set(TITLE.findall(t))-allowed_titles:
        labels.append("额外题名")
    if NEGATIVE.search(t):
        labels.append("含否定或保留语")
    if item["category"]=="互补" and re.search(r"(报警人|报案人)(?:是|为|:)?"+re.escape(fields[1]["value"]),t):
        reasons.append("人物角色冲突")
    if item["category"]=="普通":
        wrong="嫌疑人" if fields[0]["key"]=="caller" else "报警人"
        if re.search(wrong+r"(?:是|为|:)?"+re.escape(fields[0]["value"]),t):
            reasons.append("人物角色冲突")
    if binding in ("依题序","次序待核"):
        labels.append(binding)
    if all(values) and not matched:
        labels.append("核实对应")
    if len(t)>160:
        labels.append("长答复")
    return dict(complete=int(not reasons and not (set(labels)-{"依题序","长答复"})),
        n_fields=len(values),hits=sum(values),flags=labels,binding=binding,reasons=reasons,
        status={f["label"]:ok for f,ok in zip(fields,values)})

def selfcheck():
    cases=Counter()
    for split in ("dev","validation","test"):
        for q in read(DATA/(split+"_questions.json")):
            gold=q["answer"]
            assert score(q,gold)["complete"],(q["qid"],score(q,gold))
            cases["gold"]+=1
            for f in q["fields"]:
                omitted=gold.replace(f["value"],"")
                assert not score(q,omitted)["complete"],q["qid"]
                cases["omitted"]+=1
            if q["category"] in ("依赖","双对象"):
                a,b=[f["value"] for f in q["fields"][:2]]
                switched=gold.replace(a,"@").replace(b,a).replace("@",b)
                assert not score(q,switched)["complete"],q["qid"]
                cases["swapped"]+=1
            elif q["category"]=="互补":
                f=q["fields"][0]
                alternative=gold.replace(f["value"],stamps(norm(f["value"]))[0])
                assert score(q,alternative)["complete"],(q["qid"],alternative)
                bad=gold.replace(f["value"],f["value"].split("日")[0]+"日")
                assert not score(q,bad)["complete"]
                cases["date_precision"]+=1
    dump(NEW/"评分器单元核对.json",dict(cases))
    print(cases)
if __name__=="__main__":
    selfcheck()
