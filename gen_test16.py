# -*- coding: utf-8 -*-
"""测试题：与开发题同一套模板，固定随机种子，5类各40题，共200题。
题目文本不与开发题重复；每类优先使用该类开发题未用过的案件。在任何模型作答之前生成。"""
import json, random
from collections import Counter, defaultdict

R = random.Random(20261121)
W = json.load(open("data/sd/world.json")); cases, series = W["cases"], W["series"]
DEV = json.load(open("data/sd/questions.json"))
dev_q = {q["question"] for q in DEV}
usedcat = defaultdict(set)
for q in DEV:
    for c in cases:
        if c["cid"] in q["question"]:
            usedcat[q["category"]].add(c["cid"])
REG_NAME = "《云川市公安机关治安与刑事案件分类办理规范（试行）》"
ART = {"盗窃电动车": 12, "入室盗窃": 13, "电信网络诈骗": 21, "寻衅滋事": 31, "交通肇事逃逸": 41, "扒窃": 14, "非法收购废旧金属": 51}
N = 40
Q = []


def dt(c, t=True):
    s = f"{c['y']}年{c['m']}月{c['d']}日"
    return s + (f"{c['hh']}时{c['mm']:02d}分" if t else "")


def addq(cat, q, a, nodes, docs, img=False):
    if q in dev_q or any(x["question"] == q for x in Q):
        return False
    Q.append(dict(qid=f"T{len(Q)+1:03d}", category=cat, question=q, answer=a, evidence_nodes=sorted(set(nodes)),
                  evidence_docs=[d for d in docs if d], need_image=img, split="test16"))
    return True


def ordered(cat, cs):
    cs = cs[:]; R.shuffle(cs)
    return [c for c in cs if c["cid"] not in usedcat[cat]] + [c for c in cs if c["cid"] in usedcat[cat]]


def take(cat, cs, fn):
    k = 0
    for c in ordered(cat, cs):
        if k >= N:
            break
        if fn(c):
            k += 1
    assert k == N, (cat, k)


# 1 案件信息提取
def f1(c):
    kind = R.choice(["amount", "time", "officer"])
    if kind == "amount":
        return addq("案件信息提取", f"警情通报{c['cid']}中，报警人陈述的涉案财物损失价值是多少？", f"约{c['amount']}元。", [c["node"]], [c["doc_alert"]])
    if kind == "time":
        return addq("案件信息提取", f"警情通报{c['cid']}所述警情发生的时间和地点是什么？", f"{dt(c)}，{c['dist']}{c['street']}{c['lm']}附近。", [c["node"]], [c["doc_alert"]])
    return addq("案件信息提取", f"警情通报{c['cid']}由哪位民警负责跟进？作案人采用了什么手法？", f"由民警{c['officer']}负责跟进；作案人系{c['mo']}作案。", [c["node"]], [c["doc_alert"]])
take("案件信息提取", [c for c in cases if c["amount"] and not c["img_scene"]], f1)


# 2 法律条文匹配
def f2(c):
    art = ART[c["type"]]
    rule = "按刑事案件立案侦查" if c["crim"] else "处拘留（行政处罚）"
    return addq("法律条文匹配", f"依据{REG_NAME}，警情通报{c['cid']}中的行为应适用第几条？按该条规定应如何处理？",
                f"适用第{art}条（{c['type']}）；涉案价值{c['amount']}元，按该条规定应{rule}。", [c["node"], "N4"], [c["doc_alert"], f"N4:art{art}"])
take("法律条文匹配", [c for c in cases if c["type"] not in ("交通肇事逃逸", "寻衅滋事") and c["amount"] is not None], f2)

# 3 案情关联分析：以系列案中开发题未用作锚点的警情为锚点
byid = {c["cid"]: c for c in cases}
anchors = []
for s in series:
    cs = [c for c in cases if c.get("series") == s["sid"]]
    for c in cs:
        anchors.append((s, c, cs))
R.shuffle(anchors)
anchors.sort(key=lambda x: x[1]["cid"] in usedcat["案情关联分析"])
k = 0
for s, c0, cs in anchors:
    if k >= N:
        break
    others = [c for c in cs if c["cid"] != c0["cid"]]
    if addq("案情关联分析", f"警情通报{c0['cid']}的犯罪嫌疑人还涉及哪些其他警情？这些案件的共同作案手法是什么？",
            f"犯罪嫌疑人为{s['suspect']}，还涉及" + "、".join(c["cid"] for c in others) + f"；共同作案手法为{s['mo']}。",
            [c["node"] for c in cs] + ["N3"], [c["doc_alert"] for c in cs] + [c["doc_case"] for c in cs]):
        k += 1
assert k == N, k


# 4 图文证据互证
def f4(c):
    if c["plate"]:
        return addq("图文证据互证", f"警情通报{c['cid']}附图中的嫌疑车辆是什么颜色、车牌号是多少？",
                    f"{c['vcolor']}{c['vtype']}，车牌号{c['plate']}。", [c["node"]], [c["doc_alert"]], True)
    return addq("图文证据互证", f"根据警情通报{c['cid']}的附图，可疑人员的衣着特征是什么？监控点位在哪里？",
                f"可疑人员穿{c['cloth']}；监控点位为{c['street']}{c['lm']}。", [c["node"]], [c["doc_alert"]], True)
take("图文证据互证", [c for c in cases if c["img_scene"]], f4)


# 5 跨节点协同查询
def f5(c):
    kind = R.choice(["outcome", "evid", "days"])
    if kind == "outcome" or (kind == "evid" and not c["img_evid"]):
        res = c["outcome"] + ("" if c["crim"] else f"，拘留{c['detain_days']}日")
        return addq("跨节点协同查询", f"{dt(c,False)}发生在{c['dist']}{c['street']}的{c['type']}警情（{c['cid']}），犯罪嫌疑人是谁？最终如何处理？",
                    f"犯罪嫌疑人为{c['suspect']}，于{c['clear_date']}被抓获，{res}。", [c["node"], "N3"], [c["doc_alert"], c["doc_case"]])
    if kind == "evid":
        return addq("跨节点协同查询", f"警情通报{c['cid']}所涉案件的卷宗中提取的证物编号和名称是什么？犯罪嫌疑人是谁？",
                    f"证物编号{c['evid']}，名称为{c['evid_item']}；犯罪嫌疑人为{c['suspect']}。", [c["node"], "N3"], [c["doc_alert"], c["doc_case"]], True)
    return addq("跨节点协同查询", f"警情通报{c['cid']}的报警时间与犯罪嫌疑人被抓获的时间分别是什么？",
                f"报警时间为{dt(c)}，犯罪嫌疑人{c['suspect']}于{c['clear_date']}被抓获。", [c["node"], "N3"], [c["doc_alert"], c["doc_case"]])
take("跨节点协同查询", [c for c in cases if c["doc_case"] and c.get("series") is None], f5)

json.dump(Q, open("data/sd/questions_test16.json", "w"), ensure_ascii=False, indent=1)
print(len(Q), Counter(q["category"] for q in Q))
print("new-case share", {cat: sum(1 for q in Q if q["category"] == cat and not any(c in q["question"] for c in usedcat[cat])) for cat in usedcat})
