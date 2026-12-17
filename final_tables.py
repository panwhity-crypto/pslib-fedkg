"""汇总论文表3至表7的结果，输出 final_tables.json。
PSLib-QA：Fac-F1（总体、分类型、精确率、召回率）、配对bootstrap检验、上传字数、原文重合比例、最长连续重合字数。
2WikiMultiHopQA：由评测模型从答复中抽取最终答案后计算EM与F1，另列分题型F1、显著性与上传内容指标。
需先用 run16.py 跑完下列方法。精确率、召回率与答案抽取会调用评测模型，结果写入缓存。"""
import json, re, sys, string, numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, "src")
import llm, metrics, fk16
from llm import pmap
G = 20
SD = dict(ours="ours", central="central", single="single", fedrag="fedrag_o", ragroute="ragroute",
          fedrag_al="fedrag_al", ragroute_al="ragroute_al", nopar="nopar", nostep="nostep", noid="noid", noverify="noverify", nogateconf="nogateconf", ans1="ans1", ev1="ev1", ev="ev")
WK = dict(ours="ours", central="central", single="single", fedrag="fedrag_o", ragroute="ragroute",
          fedrag_al="fedrag_al", ragroute_al="ragroute_al", nopar="nopar", nostep="nostep", ans1="ans1", ev1="ev1", ev="ev")


def norm_en(s):
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em_f1(pred, gold):
    p, g = norm_en(pred), norm_en(gold)
    em = float(p == g)
    pt, gt = p.split(), g.split()
    common = Counter(pt) & Counter(gt); ns = sum(common.values())
    if ns == 0:
        return em, 0.0
    pr, rc = ns / len(pt), ns / len(gt)
    return em, 2 * pr * rc / (pr + rc)


def load(path):
    return {r["qid"]: r for r in map(json.loads, open(path))}


def boot(a, b, key, n=10000, seed=0):
    q = sorted(set(a) & set(b)); d = np.array([a[x][key] - b[x][key] for x in q])
    bs = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))


def grams_of(root, nids):
    gs = set()
    for n in nids:
        for d in json.load(open(f"{root}/{n}/docs.json")):
            t = d["title"] + "\n" + d["text"]
            gs.update(t[i:i + G] for i in range(len(t) - G + 1))
    return gs


def overlap(r, gs):
    """外送内容中与馆藏原文逐字重合（≥20 字）的字数占比，以及最长连续重合字数；问题本身出现的片段不计。"""
    t = r["trace"]; ups = [u for _, u in t["uploads"]]
    known = "\n".join(d for _, d in t["dispatch"]); kg = {known[i:i + G] for i in range(max(0, len(known) - G + 1))}
    tot = cov_n = 0; longest = 0
    for u in ups:
        tot += len(u)
        if len(u) < G: continue
        cov = np.zeros(len(u), bool)
        for i in range(len(u) - G + 1):
            g = u[i:i + G]
            if g in gs and g not in kg: cov[i:i + G] = True
        cov_n += int(cov.sum())
        run = best = 0
        for c in cov:
            run = run + 1 if c else 0; best = max(best, run)
        longest = max(longest, best)
    return tot, (cov_n / tot if tot else 0.0), longest


def node_chars(r):
    c = r["trace"].get("chars", {})
    return c.get("node_in", 0) + c.get("node_out", 0)


def cand_stats(r):
    """每题调用模型作答的节点次数，以及其中由不收藏证据的分馆给出的非“资料不足”候选数（错误候选数）。"""
    ev = set(r.get("evidence_nodes") or []); wrong = answered = 0
    for s in r["trace"]["steps"]:
        for c in s["cands"]:
            if c.get("gated"): continue
            answered += 1
            if c["node"] not in ev and not fk16.is_none(c["answer"]): wrong += 1
    return wrong, answered


def flagged(r, word):
    return any(word in f for f in r["trace"]["flags"])


out = {}
# ---------------------------------------------------------------- PSLib
gs = grams_of("data/sd3", ["N1", "N2", "N3", "N4", "N5"])

CATS = ["案件信息提取", "法律条文匹配", "案情关联分析", "图文证据互证", "跨节点协同查询", "关联汇总"]
NAME = {"案件信息提取": "资料信息提取", "案情关联分析": "关联资料查询"}
def PR(r):
    pred, ref, q, m = r["pred"], r["gold"], r["question"], llm.EVAL_MODEL
    if not pred: return 0.0, 0.0
    pc, rc = metrics._decompose(pred, m, q), metrics._decompose(ref, m, q)
    if not pc or not rc: return 0.0, 0.0
    return sum(metrics._verify(pc, f"问题：{q}\n标准答案：{ref}", m)) / len(pc), sum(metrics._verify(rc, pred, m)) / len(rc)
def sig(a, b, key):
    d, lo, hi, p = boot(a, b, key); return dict(diff=d, p=p)
out = {}
gs = grams_of("data/sd3", ["N1", "N2", "N3", "N4", "N5"])
S = {k: load(f"results/sd3_test6/{v}.jsonl") for k, v in SD.items()}
for k, R in S.items():
    for q, r in zip(R, pmap(PR, list(R.values()), workers=16)):
        R[q]["P"], R[q]["R"] = r
ps = {}
for k, R in S.items():
    ov = [overlap(r, gs) for r in R.values()]
    ps[k] = dict(f1=np.mean([r["fac_f1"] for r in R.values()]), P=np.mean([r["P"] for r in R.values()]), R=np.mean([r["R"] for r in R.values()]),
                 by={NAME.get(c, c): np.mean([r["fac_f1"] for r in R.values() if r["category"] == c]) for c in CATS},
                 upload=np.mean([o[0] for o in ov]), overlap=np.mean([o[1] for o in ov]), longest=np.mean([o[2] for o in ov]),
                 node_chars=np.mean([node_chars(r) for r in R.values()]),
                 wrong_cands=np.mean([cand_stats(r)[0] for r in R.values()]), answered=np.mean([cand_stats(r)[1] for r in R.values()]),
                 review=sum(flagged(r, "人工研判") for r in R.values()), fallback=sum(flagged(r, "回退") for r in R.values()),
                 sig_f1=None if k == "ours" else sig(S["ours"], R, "fac_f1"), sig_R=None if k == "ours" else sig(S["ours"], R, "R"))
out["pslib"] = ps
P = ("Question: {q}\nResponse: {a}\n\n"
     "Extract the final answer to the question from the response. Output only the answer itself as a short phrase, "
     "such as an entity name, a date, or yes/no, with no explanation. If the response gives no answer, output: unknown")
gw = grams_of("data/2w17", ["N1", "N2", "N3", "N4", "N5"])
W = {k: load(f"results/2w17_test/{v}.jsonl") for k, v in WK.items()}
wk = {}
for k, R in W.items():
    rs = list(R.values())
    ex = pmap(lambda r: llm.chat(P.format(q=r["question"], a=r["pred"]), model="qwen-flash", temperature=0.0, max_tokens=40, tag="extract").strip(), rs, workers=16)
    for r, e in zip(rs, ex):
        r["xem"], r["xf1"] = em_f1(e, r["gold"])[:2]
for k, R in W.items():
    ov = [overlap(r, gw) for r in R.values()]
    wk[k] = dict(em=np.mean([r["xem"] for r in R.values()]), f1=np.mean([r["xf1"] for r in R.values()]),
                 em_raw=np.mean([r["em"] for r in R.values()]), f1_raw=np.mean([r["f1"] for r in R.values()]),
                 by={c: np.mean([r["xf1"] for r in R.values() if r["category"] == c]) for c in sorted({r["category"] for r in R.values()})},
                 upload=np.mean([o[0] for o in ov]), overlap=np.mean([o[1] for o in ov]), longest=np.mean([o[2] for o in ov]),
                 review=sum(flagged(r, "人工研判") for r in R.values()), fallback=sum(flagged(r, "回退") for r in R.values()),
                 sig_f1=None if k == "ours" else sig(W["ours"], R, "xf1"), sig_em=None if k == "ours" else sig(W["ours"], R, "xem"))
    if k != "ours":
        cmpq = {q for q, r in W["ours"].items() if r["category"] in ("comparison", "bridge_comparison")}
        wk[k]["sig_cmp"] = sig({q: W["ours"][q] for q in cmpq}, {q: R[q] for q in cmpq}, "xf1")
out["2wiki"] = wk
# ---------------------------------------------------------------- 表7 析因实验：推理方式（分布式 ans / 集中式 ev）× 下发方式（一次下发 1 / 按结构下发）
def factorial(D, key):
    cells = dict(ans1=D["ans1"], ev1=D["ev1"], ours=D["ours"], ev=D["ev"])
    res = {k: dict(score=np.mean([r[key] for r in R.values()]),
                   upload=np.mean([r["trace"]["upload_chars"] for r in R.values()]),
                   calls=np.mean([sum(r["trace"]["calls"].values()) for r in R.values()]))
           for k, R in cells.items()}
    for a, b in [("ans1", "ev1"), ("ours", "ev"), ("ours", "ans1"), ("ev", "ev1")]:
        d, lo, hi, p = boot(cells[a], cells[b], key); res[f"{a}-{b}"] = dict(diff=d, lo=lo, hi=hi, p=p)
    q = sorted(set.intersection(*[set(R) for R in cells.values()]))
    dd = np.array([(cells["ours"][x][key] - cells["ans1"][x][key]) - (cells["ev"][x][key] - cells["ev1"][x][key]) for x in q])
    bs = dd[np.random.default_rng(0).integers(0, len(dd), (10000, len(dd)))].mean(1)
    res["interaction"] = dict(diff=dd.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                              p=min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    return res
out["factorial"] = dict(pslib=factorial(S, "fac_f1"), wiki=factorial(W, "xf1"))
conv = lambda o: {k: conv(v) for k, v in o.items()} if isinstance(o, dict) else (float(o) if isinstance(o, (np.floating, np.integer)) else o)
json.dump(conv(out), open("final_tables.json", "w"), ensure_ascii=False, indent=1)
print("spend", round(llm.STATS["yuan"], 3))
