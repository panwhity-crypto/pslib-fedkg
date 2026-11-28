"""sd2 -> sd3：案例编号改为案例库编号格式。
云东公警（2024）第6301号 -> DC-2024-6301；云西公警（2023）第3813号 -> XC-2023-3813。其余内容不变。"""
import json, os, re, shutil
SRC, DST = "data/sd2", "data/sd3"
ID = re.compile(r"云([东西])公警（(\d{4})）第(\d+)号")
def conv(s):
    return ID.sub(lambda m: ("DC" if m.group(1) == "东" else "XC") + f"-{m.group(2)}-{m.group(3)}", s)
def walk(x):
    if isinstance(x, str): return conv(x)
    if isinstance(x, list): return [walk(v) for v in x]
    if isinstance(x, dict): return {k: walk(v) for k, v in x.items()}
    return x
os.makedirs(DST, exist_ok=True)
for n in ["N1", "N2", "N3", "N4", "N5"]:
    os.makedirs(f"{DST}/{n}", exist_ok=True)
    if not os.path.exists(f"{DST}/{n}/images"):
        os.symlink(os.path.realpath(f"{SRC}/{n}/images"), f"{DST}/{n}/images")
    D = walk(json.load(open(f"{SRC}/{n}/docs.json")))
    for d in D:
        d["text"] = d["text"].replace("案例编号：", "案例编号：", 1)
    json.dump(D, open(f"{DST}/{n}/docs.json", "w"), ensure_ascii=False, indent=1)
for f in ["world.json", "questions.json", "questions_test16.json", "questions_devdesc.json"]:
    json.dump(walk(json.load(open(f"{SRC}/{f}"))), open(f"{DST}/{f}", "w"), ensure_ascii=False, indent=1)
