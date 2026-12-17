"""Clean live run of the synthetic cross-library experiment. Explicit opt-in required."""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

from field_score import score
from make_benchmark import DATA, ROOT
from replay import WORK, PUBLIC, read, hashjson
from reproduce import verify_tasks

NIDS = [f"N{i}" for i in range(1, 6)]
MAIN=["ours","single","central","fedrag_al","ev"]
ABLATIONS={
    "nostep":{"step":False},"nopar":{"par":False},"noid":{"idmatch":False},
    "nogate":{"gate":False},"noconf":{"conf":False,"keep_verify":True},
    "noverify":{"verify":False},"nogateconf":{"conf":False,"gate":False,"keep_verify":True}
}

ARMS = MAIN + ["original"] + list(ABLATIONS)


def source_docs(split):
    extra=read(DATA/f"{split}_docs.json")
    return {n:read(ROOT/n/"docs.json")+extra.get(n,[]) for n in NIDS}

def configure():
    sys.path.insert(0, str(PUBLIC / "src"))
    import fk16
    import baselines_orig
    import fk16_r11
    spec = importlib.util.spec_from_file_location("central_r11", fk16_r11.__file__)
    central = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(central)
    for key in ("n_top", "n_rel", "n_chunks", "ctx_cap"):
        central.CFG[key] *= len(NIDS)
    return fk16, baselines_orig, {"v56": fk16, "r11": fk16_r11, "r11_central": central}


def infer(query,arm,version,modules,bo,nodes):
    # No ground truth, type, manifest or generated case metadata is an input to this function.
    ver="v56" if arm in {"original","v56"} else arm if arm in {"r1","r11"} else version
    mod=modules[ver+"_central" if arm=="central" else ver]
    selected=["ALL"] if arm=="central" else ["N3"] if arm=="single" else NIDS
    libs={name:nodes[name] for name in selected}
    if arm=="fedrag_al":
        return bo.fedrag_aligned(query,libs,"zh")
    opts={"agg":"evidence"} if arm=="ev" else ABLATIONS.get(arm,{})
    encoder=mod.QueryEncoder(mode="mia",delta=mod.CFG["delta"])
    return mod.federated(query,libs,encoder,"zh",dict(opts))

def jobs(run, methods):
    repeats = read(DATA / "repeats.json")
    for phase in ("main", "repeat", "rewrite"):
        if run not in ("all", phase):
            continue
        for item in read(DATA / "test_questions.json"):
            for arm in methods:
                if phase != "main" and (item["qid"] not in repeats or arm not in ("ours", "fedrag_al")):
                    continue
                yield phase, item, arm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="allow billable API calls")
    parser.add_argument("--fac", action="store_true", help="also run the billable Fac-F1 judge")
    parser.add_argument("--round", choices=["main", "repeat", "rewrite", "all"], default="all")
    parser.add_argument("--methods", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    verify_tasks()
    batch = list(jobs(args.round, dict.fromkeys(args.methods)))
    if not batch:
        parser.error("repeat and rewrite support only ours and fedrag_al")
    print(f"{len(batch)} test runs planned")
    if not args.live:
        print("Dry run. No models loaded.")
        return
    if not (os.getenv("DASHSCOPE_API_KEY") or os.getenv("DASHSCOPE_KEY_FILE")):
        parser.error("Set DASHSCOPE_API_KEY or DASHSCOPE_KEY_FILE")
    folder = WORK / "live"
    folder.mkdir(parents=True, exist_ok=True)
    os.environ["LLM_CACHE"] = str(folder / "models.sqlite")
    fk, bo, mods = configure()
    import llm
    if args.fac:
        from metrics import fac_f1
    docs = source_docs("test")
    index = folder / hashjson([docs, llm.NODE_MODEL, llm.EMB_MODEL, llm.SUM_MODEL, llm.VL_MODEL])
    nodes = {}
    for name in NIDS + (["ALL"] if "central" in args.methods else []):
        sources = docs[name] if name != "ALL" else [d for n in NIDS for d in docs[n]]
        node = fk.build_node(name, sources, str(ROOT), "zh", str(index), workers=8)
        fk.bm25(node, "zh")
        nodes[name] = node
    for phase, item, arm in batch:
        qid = item["qid"]
        query = item["paraphrase" if phase == "rewrite" else "question"]
        llm.CACHE_SCOPE = f"test/{phase}/{qid}"
        answer, trace = infer(query, arm, "r11", mods, bo, nodes)
        row = dict(qid=qid, round=phase, method=arm, answer=answer,
                   upload=sum(len(text) for _, text in trace["upload"]), **score(item, answer))
        if args.fac:
            llm.CACHE_SCOPE = "evaluation-v1"
            row["fac_f1"] = fac_f1(answer, item["answer"], llm.EVAL_MODEL, query)
        path = folder / phase / arm
        path.mkdir(parents=True, exist_ok=True)
        (path / (qid + ".json")).write_text(json.dumps(row, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
