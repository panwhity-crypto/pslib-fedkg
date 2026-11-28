"""PSLib 语料按警务资料体例重排：案件事实、编号、图像不变，只改文献体例与标题。
data/sd -> data/sd2"""
import json, os, re, shutil
SRC, DST = "data/sd", "data/sd2"
ID = r"云[东西]公警（\d{4}）第\d+号"
os.makedirs(DST, exist_ok=True)
cnt = {}
for n in ["N1", "N2", "N3", "N4", "N5"]:
    os.makedirs(f"{DST}/{n}", exist_ok=True)
    if not os.path.exists(f"{DST}/{n}/images"):
        os.symlink(os.path.abspath(f"{SRC}/{n}/images"), f"{DST}/{n}/images")
    D = json.load(open(f"{SRC}/{n}/docs.json"))
    for d in D:
        t, ty, ti = d["text"], d["type"], d["title"]
        if ty == "警情通报":
            t = re.sub(r"^(云川市公安局)(.+?分局)警情通报\n通报编号：", r"《\1\2典型警情案例选编》\n案例编号：", t)
            t = re.sub(r"（报警电话尾号\d+）", "", t)   # 案例选编按脱敏体例不载报警人联系方式
            ti = ti.replace("警情通报", "警情案例"); ty = "警情案例选编"
        elif ty == "案件卷宗":
            t = t.replace("云川市公安局刑侦支队案件卷宗（摘要）", "云川警官学院侦查实务教学案例库") \
                 .replace("二、询问笔录摘录", "二、讯问要点（教学摘录）").replace("四、办案意见", "四、教学提示")
            ti = ti.replace("案件卷宗", "侦查教学案例"); ty = "侦查教学案例"
            for im in d["images"]:
                im["caption"] = im["caption"].replace("卷宗证物照片", "教学案例证物照片")
        elif ty == "研判报告":
            t = t.replace("串并案研判报告", "系列侵财案件串并研判分析（载《云川警务研究》）", 1)
            ti = ti.replace("串并案研判报告", "系列侵财案件串并研判分析"); ty = "警务期刊文章"
        elif ty == "重点人员信息":
            t = t.replace("重点人员信息登记表", "《多发性侵财犯罪作案手法汇编》条目", 1).replace("姓名：", "涉案人员：", 1) \
                 .replace("具体案件见刑侦部门卷宗", "相关案例见侦查实务教学案例库")
            ti = ti.replace("重点人员-", "作案手法汇编-"); ty = "作案手法汇编"
        d.update(text=t, type=ty, title=ti)
        cnt[(n, ty)] = cnt.get((n, ty), 0) + 1
    json.dump(D, open(f"{DST}/{n}/docs.json", "w"), ensure_ascii=False, indent=1)
shutil.copy(f"{SRC}/world.json", f"{DST}/world.json")

def fixq(q):
    s = re.sub(r"警情通报(" + ID + ")", r"\1案例", q)
    return s.replace("所涉案件的卷宗中", "所涉案件的侦查教学案例中")
for f in ["questions.json", "questions_test16.json", "questions_devdesc.json"]:
    Q = json.load(open(f"{SRC}/{f}"))
    for q in Q:
        q["question"] = fixq(q["question"])
        assert "警情通报" not in q["question"] and "卷宗" not in q["question"], q["question"]
    json.dump(Q, open(f"{DST}/{f}", "w"), ensure_ascii=False, indent=1)
for k, v in sorted(cnt.items()): print(k, v)
