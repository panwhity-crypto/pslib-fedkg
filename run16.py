# -*- coding: utf-8 -*-
"""运行器。
用法：python run16.py DATASET SPLIT METHOD
  DATASET: sd3 | 2w17
  SPLIT:   dev | agg_dev | test6（sd3）；dev | test（2w17）
  METHOD:  ours | ans1 | ev | ev1 | nopar | nostep | noid | noverify | nogate | nogateconf | noconf | nokg | single | central | fedrag_o | ragroute | fedrag_al | ragroute_al
环境变量：NQ（只跑前N题，按题型轮流取）、K（FedRAG中心保留块数）、QW（并发题数）、BUDGET_YUAN（本次运行花费上限）、TAG（输出名后缀）
"""
import os, sys, json, time, re, string
from collections import Counter, defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import llm
from llm import pmap
import fk16
from fk16 import QueryEncoder
import metrics

DS, SPLIT, METHOD = sys.argv[1], sys.argv[2], sys.argv[3]
LANG = "zh" if DS.startswith("sd") else "en"
NQ = int(os.environ.get("NQ", "0"))
QW = int(os.environ.get("QW", "6"))
TAG = os.environ.get("TAG", "")
OUT = f"results/{DS}_{SPLIT}"
os.makedirs(OUT, exist_ok=True)


def load_questions():
    if DS.startswith("sd"):
        f = {"dev": f"data/{DS}/questions.json", "test": f"data/{DS}/questions_test16.json"}.get(SPLIT, f"data/{DS}/questions_{SPLIT}.json")
    else:
        f = f"data/{DS}/questions_{SPLIT}.json"
    Q = json.load(open(f))
    if NQ:
        by = defaultdict(list)
        for q in Q:
            by[q["category"]].append(q)
        cats = sorted(by)
        out, i = [], 0
        while len(out) < NQ and any(by.values()):
            c = cats[i % len(cats)]
            if by[c]:
                out.append(by[c].pop(0))
            i += 1
        Q = out
    return Q


def load_nodes():
    root = f"data/{DS}"
    nids = sorted([d for d in os.listdir(root) if re.fullmatch(r"N\d+", d)], key=lambda x: int(x[1:]))
    docs = {n: json.load(open(f"{root}/{n}/docs.json")) for n in nids}
    if METHOD == "central":
        alld = [d for n in nids for d in docs[n]]
        node = fk16.build_node("ALL", alld, root, LANG, f"index/{DS}_central")
        # 集中式参照的检索额度与联邦整体相同：各节点额度之和
        k = len(nids) if os.environ.get("CENTRAL_BUDGET", "equal") == "equal" else 1
        for key in ("n_top", "n_rel", "n_chunks", "ctx_cap"):
            fk16.CFG[key] *= k
        print("central budget x", k, {x: fk16.CFG[x] for x in ("n_top", "n_rel", "n_chunks", "ctx_cap")}, flush=True)
        return {"ALL": node}
    nodes = {}
    for n in nids:
        nodes[n] = fk16.build_node(n, docs[n], root, LANG, f"index/{DS}")
        print(f"  built {n}: docs={len(docs[n])} ents={len(nodes[n].names)} spent={llm.spent():.2f}", flush=True)
    if METHOD == "single":
        big = max(nids, key=lambda n: len(docs[n]))
        return {big: nodes[big]}
    return nodes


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
        return em, 0.0, float(g in p and bool(g))
    pr, rc = ns / len(pt), ns / len(gt)
    return em, 2 * pr * rc / (pr + rc), float(g in p)


CFGS = dict(ours={}, ans1=dict(step=False, par=False), ev=dict(agg="evidence"), ev1=dict(agg="evidence", step=False, par=False), nopar=dict(par=False), nostep=dict(step=False), noconf=dict(conf=False), noid=dict(idmatch=False), nogate=dict(gate=False), noverify=dict(verify=False), nokg=dict(nokg=True), nogateconf=dict(gate=False, conf=False, keep_verify=True),
            single={}, central={})


def run_one(q, nodes, enc, enc_plain):
    t0 = time.time()
    if METHOD in CFGS:
        a, tr = fk16.federated(q["question"], nodes, enc, LANG, CFGS[METHOD])
    elif METHOD in ("fedrag", "fedrag_h"):
        K = int(os.environ.get("K", "40" if LANG == "zh" else "32"))
        a, tr = fk16.fedrag(q["question"], nodes, LANG, K, hybrid=(METHOD == "fedrag_h"))
    elif METHOD == "fedrag_o":
        a, tr = BO.fedrag_orig(q["question"], nodes, LANG)
    elif METHOD == "ragroute":
        a, tr = BO.ragroute(q["question"], nodes, LANG, ROUTER)
    elif METHOD == "fedrag_al":
        a, tr = BO.fedrag_aligned(q["question"], nodes, LANG)
    elif METHOD == "ragroute_al":
        a, tr = BO.ragroute_aligned(q["question"], nodes, LANG, ROUTER)
    elif METHOD == "fedgrag":
        a, tr = fk16.fedgrag(q["question"], nodes, LANG, enc_plain)
    else:
        raise SystemExit("unknown method " + METHOD)
    rec = dict(qid=q["qid"], category=q["category"], question=q["question"], gold=q["answer"], pred=a,
               evidence_nodes=q.get("evidence_nodes"), evidence_docs=q.get("evidence_docs"), secs=round(time.time() - t0, 1))
    if LANG == "zh":
        rec["fac_f1"] = metrics.fac_f1(a, q["answer"], llm.EVAL_MODEL, q["question"])
    else:
        rec["em"], rec["f1"], rec["acc"] = em_f1(a, q["answer"])
    steps = [dict(q=s["q"], raw=s.get("raw"), answer=s["answer"], fallback=s.get("fallback", False),
                  cands=[dict(node=c["node"], answer=c.get("answer", ""), conf=round(float(c.get("conf", 0)), 3), gated=c.get("gated", False),
                              ctx_docs=c.get("ctx_docs", [])) for c in s["cands"]]) for s in tr["steps"]]
    rec["trace"] = dict(plan=tr.get("plan"), referents=tr.get("referents"), calls=dict(tr["calls"]), chars=tr.get("chars", {}), n_dispatch=len(tr["dispatch"]), n_upload=len(tr["upload"]),
                        upload_chars=sum(len(u) for _, u in tr["upload"]), dispatch_chars=sum(len(d) for _, d in tr["dispatch"]),
                        uploads=tr["upload"], dispatch=tr["dispatch"], gated=tr["gated"], judge_skipped=tr["judge_skipped"],
                        judge_called=tr["judge_called"], flags=tr["flags"], steps=steps, center_ctx_chars=tr.get("center_ctx_chars"))
    return rec


import baselines_orig as BO
ROUTER = None


def load_router(nodes):
    """RAGRoute 路由器只用开发集训练：开发集问题按 8:2 随机分为训练与验证，测试集不参与训练。"""
    if DS.startswith("sd"):
        fs = [f"data/{DS}/questions.json", f"data/{DS}/questions_agg_dev.json", f"data/{DS}/questions_devdesc3.json"]
    else:
        fs = [f"data/{DS}/questions_dev.json"]
    qs = [x["question"] for f in fs if os.path.exists(f) for x in json.load(open(f))]
    rng = np.random.default_rng(42); idx = rng.permutation(len(qs)); cut = int(len(qs) * 0.8)
    return BO.build_router(nodes, [qs[i] for i in idx[:cut]], [qs[i] for i in idx[cut:]], f"index/{DS}_ragroute.pkl")


def main():
    Q = load_questions()
    print(f"{DS} {SPLIT} {METHOD} n={len(Q)} cats={dict(Counter(q['category'] for q in Q))}", flush=True)
    nodes = load_nodes()
    if METHOD in ("ragroute", "ragroute_al"):
        global ROUTER
        ROUTER = load_router(nodes)
        print("router", dict(val_acc=ROUTER["val_acc"], pos_rate=ROUTER["pos_rate"], n_train=ROUTER["n_train"], n_val=ROUTER["n_val"]), flush=True)
    enc = QueryEncoder(mode="mia", delta=fk16.CFG["delta"])
    enc_plain = QueryEncoder(mode="plain")
    s0 = llm.spent()
    recs = []
    def job(q):
        try:
            return run_one(q, nodes, enc, enc_plain)
        except RuntimeError as e:
            if "BUDGET" in str(e):
                return dict(qid=q["qid"], error=str(e))
            raise
    recs = pmap(job, Q, QW)
    ok = [r for r in recs if "error" not in r]
    fn = f"{OUT}/{METHOD}{TAG}.jsonl"
    with open(fn, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    key = "fac_f1" if LANG == "zh" else "f1"
    by = defaultdict(list)
    for r in ok:
        by[r["category"]].append(r[key])
    calls = np.mean([sum(r["trace"]["calls"].values()) for r in ok]) if ok else 0
    up = np.mean([r["trace"]["upload_chars"] for r in ok]) if ok else 0
    summ = dict(ds=DS, split=SPLIT, method=METHOD + TAG, n=len(ok), errors=len(recs) - len(ok), score=float(np.mean([r[key] for r in ok])) if ok else None,
                by_cat={c: round(float(np.mean(v)), 3) for c, v in sorted(by.items())}, calls_per_q=round(float(calls), 1),
                upload_chars_per_q=round(float(up), 1), spend=round(llm.spent(), 3), run_spend=round(llm.spent() - s0, 3), stats=dict(llm.STATS))
    if LANG == "en" and ok:
        summ["em"] = float(np.mean([r["em"] for r in ok]))
    print(json.dumps(summ, ensure_ascii=False), flush=True)
    led = "ledger.jsonl"
    with open(led, "a") as f:
        f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), **{k: summ[k] for k in ("ds", "split", "method", "n", "score", "spend")}), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
