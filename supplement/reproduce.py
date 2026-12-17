"""Offline regression tests and table reconstruction. No API or third-party imports."""
import csv
import gzip
import hashlib
from collections import defaultdict
from statistics import fmean
from pathlib import Path

from make_benchmark import DATA, create
from field_score import selfcheck
from replay import WORK, csvout, read

HERE = Path(__file__).resolve().parent
REF = HERE / "reference"
OUT = WORK / "tables"
LABEL = {"案件信息提取": "资料信息提取", "案情关联分析": "关联资料查询",
         "compositional": "组合类", "comparison": "比较类",
         "inference": "推理类", "bridge_comparison": "桥接比较类"}


def rows(name):
    path = REF / name
    with (gzip.open if name.endswith(".gz") else open)(path, "rt", encoding="utf8") as fh:
        return list(csv.DictReader(fh))


def verify_tasks():
    lock = read(HERE / "lock.json")
    if len(lock) != 10 or any(hashlib.sha256((DATA / f).read_bytes()).hexdigest() != h
                              for f, h in lock.items()):
        raise ValueError("Benchmark differs from the reference")


def history():
    structure = []
    groups = defaultdict(dict)
    for r in rows("history.csv.gz"):
        items = groups[r["dataset"], r["method"]]
        assert r["qid"] not in items
        items[r["qid"]] = r
    summary = []
    for d, size, methods in [("sd3", 240, 15), ("2w17", 700, 12)]:
        ids = groups[d, "ours"].keys()
        assert len(ids) == size and sum(k[0] == d for k in groups) == methods
        for (dataset, method), items in groups.items():
            if dataset == d:
                assert items.keys() == ids
                summary.append(dict(dataset=d, method=method, n=size,
                                    score=fmean(float(x["score"]) for x in items.values()),
                                    upload=fmean(float(x["upload"]) for x in items.values())))
        for cat in ["all", *sorted({r["category"] for r in groups[d, "ours"].values()})]:
            subset = [i for i in ids if cat == "all" or groups[d, "ours"][i]["category"] == cat]
            a, b, c, e = [fmean(float(groups[d, m][i]["score"]) for i in subset)
                          for m in ("ans1", "nopar", "nostep", "ours")]
            structure.append(dict(dataset=d, category=cat, n=len(subset), ans1=a, nopar=b,
                                  nostep=c, ours=e, gain=e-a, interaction=e-b-c+a))
    csvout(OUT / "history.csv", summary)
    csvout(OUT / "structure.csv", structure)
    cells = rows("cells.csv")
    assert len({(r["table"], r["row"], r["column"]) for r in cells}) == len(cells) == 110
    for r in cells:
        items = list(groups[r["dataset"], r["method"]].values())
        if r["table"] in ("5", "6") and r["category"] != "总体":
            items = [x for x in items if LABEL.get(x["category"], x["category"]) == r["category"]]
        field = r["field"]
        value = fmean(float(x[field]) for x in items)
        printed = format(value, ".0f" if field in ("longest", "upload") else ".3f")
        assert printed == r.pop("corrected"), (r, value)
        r.update(n=len(items), value=value, printed=printed)
    for i in range(3, 8):
        csvout(OUT / f"table{i}.csv", [r for r in cells if r["table"] == str(i)])
    print("History: 12,000 rows, 110/110 revised cells matched")


def supplemental():
    expected = dict(ours=63, original=53, nopar=36, nostep=55, noid=39, single=0,
                    central=90, ev=88, fedrag_al=50, nogate=61, noconf=61, noverify=64, nogateconf=58)
    tasks = {q["qid"]: q["category"] for q in read(DATA / "test_questions.json")}
    repeated = set(read(DATA / "repeats.json"))
    data = rows("test.csv.gz")
    assert len(data) == 1968
    output = []
    for run in ("main", "repeat", "rewrite"):
        for method in (expected if run == "main" else ["ours", "fedrag_al"]):
            batch = [x for x in data if x["round"] == run and x["method"] == method]
            ids = set(tasks) if run == "main" else repeated
            assert len(batch) == len(ids) and {x["qid"] for x in batch} == ids
            assert all(tasks[x["qid"]] == x["category"] for x in batch)
            core = [x for x in batch if x["category"] != "普通"]
            counts = {k: sum(int(x[k]) for x in core) for k in ("complete", "final", "strict")}
            if run == "main":
                assert len(core) == 120 and counts["final"] == expected[method]
            types = {c: sum(int(x["final"]) for x in batch if x["category"] == c)
                     for c in ("互补", "依赖", "双对象", "普通")}
            output.append(dict(round=run, method=method, n=len(core), **counts, **types,
                               ordinary_n=len(batch)-len(core),
                               fac_f1=fmean(float(x["fac_f1"]) for x in core),
                               upload=fmean(float(x["upload"]) for x in core)))
    csvout(OUT / "table8.csv", output[:13])
    csvout(OUT / "repeats.csv", output[13:])
    print("Supplement: 1,968 rows, 13/13 main counts matched")


def slots():
    results = []
    for mode, target in [("mia", (652, 373)), ("plain", (653, 364))]:
        batch = [r for r in rows("slots.csv.gz") if r["mode"] == mode]
        assert len(batch) == len({x["qid"] for x in batch}) == 700
        assert all(x["matched"] == "1" and x["structured_slots"] == x["wide_slots"] for x in batch)
        totals = {k: sum(int(x[k]) for x in batch)
                  for k in ("structured_slots", "wide_slots", "structured_all", "wide_all")}
        assert tuple(totals.values()) == (51420, 51420, *target)
        results.append(dict(mode=mode, **totals))
    csvout(OUT / "slots.csv", results)
    print("Retrieval: 700 paired queries per setting, 51,420 slots per arm")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable regression checks")
    OUT.mkdir(parents=True, exist_ok=True)
    create()
    verify_tasks()
    selfcheck()
    history()
    supplemental()
    slots()
