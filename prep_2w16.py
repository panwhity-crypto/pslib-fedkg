# -*- coding: utf-8 -*-
"""2WikiMultiHopQA 划分：HippoRAG 1000题子集，按题型分层抽开发60题、测试700题（随机种子固定）；
语料=这760题所附候选段落的并集；按段落向量 K-means 聚类划分到5个节点（E7另做10、20节点划分）。在任何模型作答之前生成。"""
import json, os, random
from collections import Counter
import numpy as np
from sklearn.cluster import KMeans
import sys
sys.path.insert(0, "src")
import llm

R = random.Random(20261121)
D = json.load(open("data/2w/raw/2wikimultihopqa.json"))
by = {}
for x in D:
    by.setdefault(x["type"], []).append(x)
dev, test = [], []
for t, xs in sorted(by.items()):
    R.shuffle(xs)
    nd = round(60 * len(xs) / len(D)); nt = round(700 * len(xs) / len(D))
    dev += xs[:nd]; test += xs[nd:nd + nt]
print("dev", len(dev), Counter(x["type"] for x in dev), "test", len(test), Counter(x["type"] for x in test))
P = {}
for x in dev + test:
    for title, sents in x["context"]:
        text = " ".join(s.strip() for s in sents).strip()
        P.setdefault((title, text), None)
passages = [dict(title=t, text=s) for (t, s) in P]
print("passages", len(passages), "mean words", int(np.mean([len(p["text"].split()) for p in passages])))
E_ = llm.embed([f"{p['title']}\n{p['text']}" for p in passages])
print("spent", round(llm.spent(), 3))


def split(k, out):
    lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit(E_).labels_
    order = np.argsort(-np.bincount(lab)); remap = {int(c): i + 1 for i, c in enumerate(order)}
    nodes = {f"N{i}": [] for i in range(1, k + 1)}
    t2n = {}
    for p, l in zip(passages, lab):
        nid = f"N{remap[int(l)]}"; j = len(nodes[nid]) + 1
        nodes[nid].append(dict(doc_id=f"{nid}-D{j:04d}", node=nid, title=p["title"], type="wiki", text=f"{p['title']}\n{p['text']}"))
        t2n.setdefault(p["title"], set()).add(nid)
    for nid, ds in nodes.items():
        os.makedirs(f"{out}/{nid}", exist_ok=True)
        json.dump(ds, open(f"{out}/{nid}/docs.json", "w"), ensure_ascii=False)

    def conv(x, i, pre):
        sup = list(dict.fromkeys(t for t, _ in x["supporting_facts"]))
        ns = sorted({n for t in sup for n in t2n.get(t, [])})
        return dict(qid=f"{pre}{i+1:03d}", question=x["question"], answer=x["answer"], category=x["type"],
                    support_titles=sup, evidence_nodes=ns, n_support_nodes=len(ns))
    json.dump([conv(x, i, "WD") for i, x in enumerate(dev)], open(f"{out}/questions_dev.json", "w"), ensure_ascii=False, indent=1)
    json.dump([conv(x, i, "WT") for i, x in enumerate(test)], open(f"{out}/questions_test.json", "w"), ensure_ascii=False, indent=1)
    print(out, {n: len(d) for n, d in nodes.items()})


split(5, "data/2w16")
split(10, "data/2w16_n10")
split(20, "data/2w16_n20")
