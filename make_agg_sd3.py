"""关联汇总题（sd3，第六类）。
围绕一个对象汇总多篇资料：同一街道的同类案例、同一年份采用同一手法的案例、同一辖区采用同一手法的案例。
答案涉及 3～6 篇案例资料，事实均取自案例选编原文（编号、地点、日期、损失金额），由世界设定直接生成标准答案。
题目先生成、后跑模型；生成后不增删、不改措辞。用法：python make_agg_sd3.py"""
import json, random
from collections import defaultdict

W = json.load(open("data/sd3/world.json"))["cases"]
CAT = "关联汇总"


def date(c):
    return f"{c['y']}年{c['m']}月{c['d']}日"


def groups(keys, cond=lambda c: True):
    g = defaultdict(list)
    for c in W:
        if cond(c):
            g[tuple(c[k] for k in keys)].append(c)
    return [sorted(v, key=lambda c: (c["y"], c["m"], c["d"])) for v in g.values() if 3 <= len(v) <= 6]


def item(form, cs):
    c0 = cs[0]
    if form == "A":
        q = f"{c0['dist']}{c0['street']}发生过哪些{c0['type']}案例？请列出各案例的编号及涉案损失金额。"
        parts = [f"{c['cid']}，损失约{c['amount']}元" for c in cs]
    elif form == "B":
        q = f"{c0['y']}年采用“{c0['mo']}”手法作案的案例有哪些？请列出各案例的编号及发生地点。"
        parts = [f"{c['cid']}，发生在{c['dist']}{c['street']}" for c in cs]
    else:
        q = f"{c0['dist']}采用“{c0['mo']}”手法作案的案例有哪些？请列出各案例的编号及发生日期。"
        parts = [f"{c['cid']}，发生于{date(c)}" for c in cs]
    ans = f"共{len(cs)}起：" + "；".join(parts) + "。"
    docs = [c["doc_alert"] for c in cs]
    return dict(category=CAT, question=q, answer=ans, form=form,
                evidence_nodes=sorted({d.split("-")[0] for d in docs}), evidence_docs=docs, need_image=False)


A = groups(("dist", "street", "type"), cond=lambda c: bool(c.get("amount")))
B = groups(("mo", "y"))
C = groups(("mo", "dist"))
rng = random.Random(20261123)
for g in (A, B, C):
    rng.shuffle(g)
quota = dict(A=(12, 12), B=(13, 13), C=(15, 15))   # (开发集, 测试集)
dev, test = [], []
for form, pool in (("A", A), ("B", B), ("C", C)):
    nd, nt = quota[form]
    assert len(pool) >= nd + nt, (form, len(pool))
    dev += [item(form, cs) for cs in pool[:nd]]
    test += [item(form, cs) for cs in pool[nd:nd + nt]]
for i, x in enumerate(dev):
    x["qid"] = f"QA{i + 1:03d}"
for i, x in enumerate(test):
    x["qid"] = f"TA{i + 1:03d}"
json.dump(dev, open("data/sd3/questions_agg_dev.json", "w"), ensure_ascii=False, indent=1)
json.dump(test, open("data/sd3/questions_agg_test.json", "w"), ensure_ascii=False, indent=1)
print("A", len(A), "B", len(B), "C", len(C), "dev", len(dev), "test", len(test))
