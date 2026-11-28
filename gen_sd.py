# -*- coding: utf-8 -*-
"""合成公安自建数据集(SD)生成器。
5个物理隔离节点，约500篇（警情通报、地方公安工作志、公安文献资料、规范性文件，
另含刑侦卷宗/询问笔录），配图；120题，5类场景各24题。全部为虚构、已"脱敏"(化名"X某Y")。
世界模型保证标准答案可由语料（含图像）唯一推出，并刻意制造：
  - 跨节点证据分散（警情在分局分馆、处理结果在刑侦资料室、条文在法制资料室、统计在市局图书馆）
  - 仅存在于图像中的关键事实（车牌、衣着颜色、证物编号）
  - 字面相近而语境不同的干扰案件（同类型、同街道、相近时间）
"""
import json, os, random, math, sys
from PIL import Image, ImageDraw, ImageFont

R = random.Random(20261107)
OUT = sys.argv[1] if len(sys.argv) > 1 else "data/sd"
FONT = "C:/Windows/Fonts/msyh.ttc"

CITY = "云川市"
DIST = {"东城区": ["和平路", "解放街", "滨江大道", "春晖路", "东湖巷"],
        "南湖区": ["湖滨路", "南苑街", "望湖大道", "金桥路", "柳岸巷"],
        "西城区": ["西环路", "长乐街", "建设大道", "青年路", "西关巷"],
        "北山区": ["北站路", "山前街", "工业大道", "松林路", "北坡巷"]}
LANDMARK = ["农贸市场", "地铁站B口", "小区地下车库", "商业广场", "网吧", "中学门口", "公交枢纽", "物流园", "夜市", "城中村出租屋"]
NODES = {
    "N1": {"name": "东城分局图书分馆", "dists": ["东城区", "南湖区"], "unit": "东城分局"},
    "N2": {"name": "西城分局图书分馆", "dists": ["西城区", "北山区"], "unit": "西城分局"},
    "N3": {"name": "刑侦支队专业资料室"},
    "N4": {"name": "法制支队专业资料室"},
    "N5": {"name": "市公安局图书馆"},
}
UNIT_OF = {"东城区": "东城分局", "南湖区": "东城分局南湖派出所", "西城区": "西城分局", "北山区": "西城分局北山派出所"}
SUR = list("王李张刘陈杨赵黄周吴徐孙胡朱高林何郭马罗梁宋郑谢韩唐冯于董萧程曹袁邓许傅沈曾彭吕苏卢蒋蔡贾丁魏薛叶阎余潘杜戴夏钟汪田任姜范方石姚谭廖邹熊金陆郝孔白崔康毛邱秦江史顾侯邵孟龙万段雷钱汤尹黎易常武乔贺赖龚文")
GIV = list("伟强磊军洋勇杰涛明超华平刚辉鹏飞斌宇浩凯健俊帆帅旭宁龙林波晨轩昊峰毅欣婷静敏丽芳娜燕霞红梅琳雪颖倩")
COLORS = ["红色", "白色", "黑色", "银灰色", "蓝色", "黄色", "绿色"]
CLOTH = ["红色上衣", "白色上衣", "黑色上衣", "灰色卫衣", "蓝色夹克", "黄色外套", "绿色T恤"]
VEH = ["电动自行车", "两轮摩托车", "小型轿车", "面包车", "三轮车"]
ITEMS = ["黑色双肩包", "银色笔记本电脑", "金色手链", "白色手机", "棕色钱包", "蓝色行李箱", "红色首饰盒"]

# 案件类型 -> (规范条款号, 行为描述, 处罚规则)
CTYPES = {
    "盗窃电动车": dict(art=12, verb="盗窃他人电动自行车", veh=True),
    "入室盗窃": dict(art=13, verb="非法进入他人住宅窃取财物", veh=False),
    "电信网络诈骗": dict(art=21, verb="通过电话、网络虚构事实骗取财物", veh=False),
    "寻衅滋事": dict(art=31, verb="在公共场所随意殴打、追逐、拦截他人", veh=False),
    "交通肇事逃逸": dict(art=41, verb="发生交通事故后驾车逃离现场", veh=True),
    "扒窃": dict(art=14, verb="在公共场所或公共交通工具上窃取他人随身携带财物", veh=False),
    "非法收购废旧金属": dict(art=51, verb="非法收购生产性废旧金属", veh=True),
}
THRESH = {12: 2000, 13: 0, 14: 0, 21: 3000, 31: None, 41: None, 51: 5000}
REG_NAME = "《云川市公安机关治安与刑事案件分类办理规范（试行）》"
INTERP_NAME = "《关于适用〈云川市公安机关治安与刑事案件分类办理规范〉若干问题的解释》"

used_names = set()
def name():
    while True:
        n = R.choice(SUR) + "某" + R.choice(GIV)
        if n not in used_names:
            used_names.add(n); return n
def plate():
    return "云A·" + "".join(R.choice("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789") for _ in range(5))

FILLER = [
    "接警后，值班民警按照“快速响应、规范处置”的要求第一时间赶赴现场，并同步开展现场保护和周边走访工作。",
    "辖区派出所随即组织社区民警对周边商户和住户开展走访，调取沿线视频监控，固定相关证据。",
    "分局提醒广大群众提高防范意识，妥善保管个人财物，发现可疑情况及时拨打110报警。",
    "当前正值季节性案件高发期，各所队要落实巡防勤务，加大重点时段、重点部位的巡逻密度。",
    "现场勘查人员对作案现场进行了拍照、提取痕迹物证，并按规定制作现场勘验笔录。",
    "本次警情已录入警综平台，相关线索已推送至刑侦部门研判。",
    "社区民警同步开展了入户宣传，发放防范宣传资料，提示居民规范停放车辆、锁好门窗。",
    "各单位要严格落实首接责任制，做到有警必接、有案必查，及时向报警人反馈处置进展。",
    "为进一步提升群众安全感，分局将持续深化“警网融合”机制，推动警务前移、力量下沉。",
    "请各所队结合本辖区实际，认真梳理近期同类警情，分析研判发案规律，有针对性地调整防控措施。",
    "案件处置过程中，民警全程佩戴执法记录仪，确保执法过程规范、可回溯。",
    "下一步，分局将会同街道、物业等单位加强技防设施建设，补齐视频监控盲区。",
]
BANK = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/filler_bank.json")))
TOP = {"alert": ["接处警与现场处置", "社区警务与群防群治", "治安防控与巡逻勤务", "反诈宣传与群众工作"],
       "case": ["刑侦工作与视频侦查", "涉案财物与证据管理", "法制审核与执法规范"],
       "reg": ["法制审核与执法规范", "涉案财物与证据管理", "警务保障与队伍建设", "重点场所与行业管理"],
       "zhi": ["公安史志与年度工作回顾", "治安防控与巡逻勤务", "警务保障与队伍建设", "交通管理与道路安全"],
       "lit": ["公安理论研究与对策分析", "刑侦工作与视频侦查", "社区警务与群防群治", "反诈宣传与群众工作"]}
def filler(k, kind="alert"):
    pool = FILLER + [x for t in TOP[kind] for x in BANK.get(t, [])]
    return "".join(R.sample(pool, k))
def para(n_chars, kind):
    out = []; L = 0
    while L < n_chars:
        p = filler(R.randint(3, 6), kind); out.append(p); L += len(p)
    return "\n\n".join(out)

# ---------------- 世界模型 ----------------
def mkdate(y):
    m = R.randint(1, 12); d = R.randint(1, 28)
    return y, m, d, R.randint(0, 23), R.randint(0, 59)

cases = []
def new_case(i, ctype=None, dist=None, suspect=None):
    ctype = ctype or R.choice(list(CTYPES))
    dist = dist or R.choice(list(DIST))
    y, m, d, hh, mm = mkdate(R.choice([2023, 2024]))
    node = "N1" if dist in NODES["N1"]["dists"] else "N2"
    seq = R.randint(100, 999)
    cid = f"云{'东' if node=='N1' else '西'}公警（{y}）第{seq:03d}{i%10}号"
    amt = None
    if ctype in ("盗窃电动车", "入室盗窃", "电信网络诈骗", "扒窃", "非法收购废旧金属"):
        amt = R.choice([800, 1200, 1500, 1800, 2400, 2600, 3200, 3600, 4500, 5200, 6800, 8800, 12000, 15600, 23000, 46000])
    c = dict(cid=cid, idx=i, type=ctype, dist=dist, street=R.choice(DIST[dist]), lm=R.choice(LANDMARK),
             y=y, m=m, d=d, hh=hh, mm=mm, node=node, victim=name(), reporter_phone_tail=f"{R.randint(0,9999):04d}",
             amount=amt, suspect=suspect or name(), plate=plate() if CTYPES[ctype]["veh"] else None,
             vcolor=R.choice(COLORS), vtype=R.choice(VEH) if CTYPES[ctype]["veh"] else None,
             cloth=R.choice(CLOTH), item=R.choice(ITEMS) if ctype in ("入室盗窃", "扒窃") else None,
             evid=f"WZ-{y}-{m:02d}{d:02d}-{R.randint(1,9):02d}", officer=name(),
             clear_days=R.randint(3, 60), img_scene=False, img_evid=False)
    # 处理结果（刑侦卷宗中）
    art = CTYPES[ctype]["art"]; th = THRESH[art]
    if th is None:
        crim = R.random() < 0.5
    else:
        crim = (amt or 0) >= th
    c["crim"] = crim
    c["outcome"] = "刑事立案侦查" if crim else "给予行政拘留处罚"
    c["detain_days"] = None if crim else R.choice([5, 7, 10, 12, 15])
    return c

MO = {"盗窃电动车": ["使用强磁开锁器破坏车锁", "利用改装万能钥匙打开车锁", "剪断车锁后推行离开", "趁车主临时停车未锁车之机"],
      "入室盗窃": ["冒充快递员敲门踩点", "趁夜间翻越围墙进入", "撬压防盗门锁芯", "从未关闭的窗户攀爬进入"],
      "电信网络诈骗": ["冒充电商客服以退款为由诱导转账", "冒充公检法人员以涉嫌洗钱为由要求转账", "以刷单返利为名诱骗转账", "冒充熟人借钱"],
      "扒窃": ["在早高峰地铁车厢内用镊子夹取", "在公交车上用刀片划包", "趁人群拥挤顺手牵羊", "以问路为掩护分散事主注意"],
      "寻衅滋事": ["酒后与他人发生口角后动手", "以琐事为由纠集多人追逐拦截"],
      "交通肇事逃逸": ["夜间超速行驶撞人后逃离", "倒车时刮撞行人后驶离"],
      "非法收购废旧金属": ["以废品回收站名义低价收购电缆", "收购来源不明的井盖和电缆"]}
# 系列案：同一嫌疑人跨辖区多次作案
series = []
i = 0
for s in range(30):
    sus = name(); ct = R.choice(["盗窃电动车", "入室盗窃", "扒窃", "电信网络诈骗"])
    k = R.choice([2, 2, 3, 3, 4])
    ds = R.sample(list(DIST), min(k, 4)) if k <= 4 else None
    grp = []
    for j in range(k):
        c = new_case(i, ct, ds[j % len(ds)], sus); c["series"] = s; i += 1; grp.append(c); cases.append(c)
    # 系列案共同作案手法
    mo = R.choice(MO[ct])
    for c in grp: c["mo"] = mo
    series.append(dict(sid=s, suspect=sus, cases=[c["cid"] for c in grp], mo=mo))
# 普通案件 + 干扰案件
while len(cases) < 220:
    c = new_case(i); c["series"] = None
    c["mo"] = R.choice(MO[c["type"]])
    cases.append(c); i += 1
    if R.random() < 0.35:  # 干扰案：同类型同街道相近日期，细节不同
        d2 = new_case(i, c["type"], c["dist"]); d2["street"] = c["street"]; d2["y"] = c["y"]; d2["m"] = c["m"]
        d2["d"] = min(28, c["d"] + R.randint(1, 3)); d2["series"] = None; d2["mo"] = c["mo"]; cases.append(d2); i += 1
# 按最终日期生成案件编号并去重
for c in cases:
    c["cid"] = f"云{'东' if c['node']=='N1' else '西'}公警（{c['y']}）第{R.randint(1000,9999)}号"
seen = set()
for c in cases:
    while c["cid"] in seen:
        c["cid"] = c["cid"][:-5] + f"{R.randint(1000,9999)}号"
    seen.add(c["cid"])
for s in series:
    s["cases"] = [c["cid"] for c in cases if c.get("series") == s["sid"]]
# 图像标记
for c in cases:
    if c["plate"] and R.random() < 0.75: c["img_scene"] = True
    elif R.random() < 0.35: c["img_scene"] = True
    if R.random() < 0.4: c["img_evid"] = True

def dt(c, t=True):
    s = f"{c['y']}年{c['m']}月{c['d']}日"
    return s + (f"{c['hh']}时{c['mm']:02d}分" if t else "")

# ---------------- 图像 ----------------
def font(sz): return ImageFont.truetype(FONT, sz)
def draw_scene(c, path):
    W = 512; img = Image.new("RGB", (W, W), (R.randint(60, 110),) * 3); g = ImageDraw.Draw(img)
    g.rectangle([0, 330, W, W], fill=(80, 80, 85))
    for k in range(6): g.line([(k * 100, 420), (k * 100 + 50, 420)], fill=(230, 230, 230), width=4)
    rgb = {"红色": (200, 30, 30), "白色": (235, 235, 235), "黑色": (25, 25, 25), "银灰色": (170, 170, 175),
           "蓝色": (30, 70, 200), "黄色": (230, 200, 30), "绿色": (40, 150, 60)}[c["vcolor"]]
    if c["plate"]:
        g.rounded_rectangle([110, 230, 400, 360], 20, fill=rgb); g.ellipse([140, 340, 200, 400], fill=(10, 10, 10)); g.ellipse([310, 340, 370, 400], fill=(10, 10, 10))
        g.rectangle([180, 300, 330, 336], fill=(20, 60, 180)); g.text((188, 300), c["plate"], font=font(26), fill=(255, 255, 255))
        g.text((20, 440), f"嫌疑车辆：{c['vcolor']}{c['vtype']}", font=font(22), fill=(255, 255, 0))
    else:
        g.ellipse([226, 140, 286, 200], fill=(230, 190, 160)); g.rectangle([206, 200, 306, 320], fill=rgb_cloth(c["cloth"]))
        g.text((20, 440), f"可疑人员衣着：{c['cloth']}", font=font(22), fill=(255, 255, 0))
    g.rectangle([0, 0, W, 34], fill=(0, 0, 0))
    g.text((8, 4), f"监控点位：{c['street']}{c['lm']}  {c['y']}-{c['m']:02d}-{c['d']:02d} {c['hh']:02d}:{c['mm']:02d}", font=font(18), fill=(255, 255, 255))
    img.save(path, "JPEG", quality=90)
def rgb_cloth(s):
    for k, v in {"红": (200, 30, 30), "白": (235, 235, 235), "黑": (25, 25, 25), "灰": (130, 130, 130), "蓝": (30, 70, 200), "黄": (230, 200, 30), "绿": (40, 150, 60)}.items():
        if k in s: return v
    return (100, 100, 100)
def draw_evid(c, path):
    W = 512; img = Image.new("RGB", (W, W), (225, 220, 205)); g = ImageDraw.Draw(img)
    g.rectangle([60, 60, 452, 300], outline=(60, 60, 60), width=3)
    g.text((150, 160), "[证物照片]", font=font(30), fill=(90, 90, 90))
    g.rectangle([60, 320, 452, 470], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
    item = c["item"] or ("作案工具：强磁开锁器" if "磁" in c["mo"] else "涉案手机一部")
    g.text((75, 330), f"证物编号：{c['evid']}", font=font(22), fill=(0, 0, 0))
    g.text((75, 370), f"名称：{item}", font=font(22), fill=(0, 0, 0))
    g.text((75, 410), f"提取人：{c['officer']}", font=font(22), fill=(0, 0, 0))
    img.save(path, "JPEG", quality=90)
    c["evid_item"] = item

# ---------------- 文档 ----------------
docs = {k: [] for k in NODES}
def add(node, title, dtype, text, images=None):
    did = f"{node}-D{len(docs[node])+1:03d}"
    docs[node].append(dict(doc_id=did, node=node, title=title, type=dtype, text=text, images=images or []))
    return did

os.makedirs(OUT, exist_ok=True)
for n in NODES: os.makedirs(f"{OUT}/{n}/images", exist_ok=True)

for c in cases:
    imgs = []
    node = c["node"]
    if c["img_scene"]:
        p = f"{node}/images/{c['idx']:04d}_scene.jpg"; draw_scene(c, f"{OUT}/{p}")
        imgs.append(dict(path=p, kind="scene", caption=f"{c['cid']}附图1：现场监控截图"))
    body = (f"{CITY}公安局{UNIT_OF[c['dist']]}警情通报\n通报编号：{c['cid']}\n\n"
            f"{dt(c)}，{UNIT_OF[c['dist']]}接群众{c['victim']}（报警电话尾号{c['reporter_phone_tail']}）报警称，"
            f"在{c['dist']}{c['street']}{c['lm']}附近发生一起{c['type']}警情。")
    if c["amount"]: body += f"据报警人陈述，涉案财物损失价值约{c['amount']}元。"
    if c["type"] == "寻衅滋事": body += "报警人称一名男子在现场无故推搡、殴打他人，致一人轻微伤。"
    if c["type"] == "交通肇事逃逸": body += "一辆机动车与行人发生碰撞后驶离现场，伤者已送医救治。"
    body += f"经初步调查，作案人系{c['mo']}实施作案。"
    if c["img_scene"]:
        body += ("现场监控拍到嫌疑车辆，车辆颜色、车牌号等信息详见附图1。" if c["plate"] else "现场监控拍到一名可疑人员，其衣着特征详见附图1。")
    elif c["plate"]:
        body += f"据目击者反映，嫌疑车辆为一辆{c['vcolor']}{c['vtype']}，车牌号{c['plate']}。"
    body += f"\n\n{para(R.randint(500,900),'alert')}\n\n本警情由民警{c['officer']}负责跟进，后续侦办情况移交刑侦部门。\n\n{para(R.randint(300,600),'alert')}"
    c["doc_alert"] = add(node, f"{c['cid']}警情通报", "警情通报", body, imgs)

GENQA = ["问：你的身份信息？\n答：（已脱敏，略）。\n", "问：你的工作情况？\n答：平时打零工，没有固定工作。\n", "问：你以前是否受过处罚？\n答：（已脱敏，略）。\n",
         "问：作案前是否踩过点？\n答：在附近转了几圈。\n", "问：作案时有没有同伙？\n答：没有，就我一个人。\n", "问：你作案的工具从哪里来？\n答：在网上买的。\n",
         "问：你作案后去了哪里？\n答：回了出租屋。\n", "问：你的手机号码是多少？\n答：（已脱敏，略）。\n", "问：你对自己的行为有什么认识？\n答：我知道错了，愿意退赔。\n",
         "问：民警是否向你告知了权利义务？\n答：告知了，我清楚。\n", "问：你是否需要翻译？\n答：不需要。\n", "问：你为什么作案？\n答：手头紧，想弄点钱花。\n",
         "问：你是否认识被害人？\n答：不认识。\n", "问：你还有什么要补充的？\n答：没有了。\n"]
# 刑侦卷宗 / 询问笔录 (N3)：处理结果、嫌疑人、到案时间、证物
for c in cases:
    if R.random() < 0.42 or c.get("series") is not None:
        imgs = []
        if c["img_evid"]:
            p = f"N3/images/{c['idx']:04d}_evid.jpg"; draw_evid(c, f"{OUT}/{p}")
            imgs.append(dict(path=p, kind="evidence", caption=f"{c['cid']}卷宗证物照片"))
        cy, cm, cd = c["y"], c["m"], c["d"] + c["clear_days"]
        while cd > 28: cd -= 28; cm += 1
        if cm > 12: cm -= 12; cy += 1
        c["clear_date"] = f"{cy}年{cm}月{cd}日"
        res = (f"该案已于{c['clear_date']}{c['outcome']}" + ("。" if c["crim"] else f"，拘留{c['detain_days']}日。"))
        t = (f"{CITY}公安局刑侦支队案件卷宗（摘要）\n关联警情：{c['cid']}\n案由：{c['type']}\n\n"
             f"一、基本案情\n{dt(c,False)}，{c['dist']}{c['street']}发生{c['type']}案件（关联警情{c['cid']}）。"
             f"经侦查，犯罪嫌疑人{c['suspect']}有重大作案嫌疑，于{c['clear_date']}被抓获归案。{res}\n\n"
             f"二、询问笔录摘录\n问：你是否知道为什么被带到公安机关？\n答：知道，因为我{CTYPES[c['type']]['verb'].replace('他人','别人')}的事情。\n"
             f"问：你是如何作案的？\n答：我是{c['mo']}的。\n问：作案后赃物如何处理？\n答：" +
             R.choice(["卖给了城郊的废品收购点。", "还没来得及处理就被抓了。", "在网上转卖了。", "钱已经花掉了。"]) + "\n"
             + "".join(R.sample(GENQA, R.randint(6, 10))) +
             f"问：以上所说是否属实？\n答：属实。\n\n三、证据情况\n")
        t += ("本案提取证物一件，证物编号、名称等信息见卷宗证物照片。" if c["img_evid"] else f"本案提取证物一件，证物编号{c['evid']}。")
        t += f"\n\n四、办案意见\n{para(R.randint(1200,2000),'case')}\n\n承办人：{c['officer']}"
        c["doc_case"] = add("N3", f"{c['cid']}案件卷宗", "案件卷宗", t, imgs)
    else:
        c["doc_case"] = None

# 系列案串并案分析报告 (N3)
for s in series:
    cs = [c for c in cases if c.get("series") == s["sid"]]
    if R.random() < 0.5:
        t = (f"串并案研判报告\n\n经研判，以下警情作案手法相近（均为{s['mo']}），疑为同一人所为：" +
             "、".join(c["cid"] for c in cs) + f"。目前已锁定犯罪嫌疑人。\n\n{para(800,'case')}")
        add("N3", f"串并案研判报告-{s['sid']+1:02d}", "研判报告", t)

# 规范性文件 / 法律条文解释 (N4)
PEN = {12: ("盗窃电动自行车价值不满2000元的，处五日以上十五日以下拘留；价值2000元以上的，按刑事案件立案侦查。"),
       13: ("非法进入他人住宅窃取财物的，不论数额大小，一律按刑事案件立案侦查。"),
       14: ("扒窃的，不论数额大小，一律按刑事案件立案侦查。"),
       21: ("诈骗数额不满3000元的，处五日以上十五日以下拘留；数额3000元以上的，按刑事案件立案侦查。"),
       31: ("情节较轻的，处五日以上十日以下拘留；致人轻伤以上或多次实施的，按刑事案件立案侦查。"),
       41: ("交通肇事后逃逸的，吊销机动车驾驶证；致人重伤、死亡的，按刑事案件立案侦查。"),
       51: ("非法收购生产性废旧金属价值不满5000元的，处五日以上十日以下拘留；5000元以上的，按刑事案件立案侦查。")}
for art, txt in PEN.items():
    ct = [k for k, v in CTYPES.items() if v["art"] == art][0]
    t = (f"{REG_NAME}（节选）\n\n第{art}条　【{ct}】对{CTYPES[ct]['verb']}的行为，依照本条办理。{txt}\n\n"
         f"第{art}条之一　办理本条规定的案件，应当全面收集现场监控、证人证言、赃物去向等证据。\n\n{para(1000,'reg')}")
    add("N4", f"{REG_NAME}第{art}条", "规范性文件", t)
    t2 = (f"{INTERP_NAME}\n\n关于第{art}条的适用。实践中对“{CTYPES[ct]['verb']}”的认定，应当结合作案手段、涉案价值综合判断。"
          f"本条所称数额，以报警人陈述并经价格认定的财物损失价值为准。{txt}\n\n{para(1200,'reg')}")
    add("N4", f"关于第{art}条的解释", "法律条文解释", t2)
# 其他规范性文件填充（干扰）
for k in range(46):
    topic = R.choice(["执法记录仪使用", "涉案财物管理", "接处警工作", "案件审核", "证据保管", "社区警务", "警情信息发布", "视频监控调取"])
    t = (f"{CITY}公安局关于规范{topic}工作的通知（{R.choice([2022,2023,2024])}年第{k+1}号）\n\n"
         f"为进一步规范{topic}工作，结合本市实际，现就有关事项通知如下：\n一、" + para(500,'reg') + "\n二、" + para(500,'reg') + "\n三、" + para(400,'reg'))
    add("N4", f"关于规范{topic}工作的通知-{k+1}", "规范性文件", t)

# 地方公安工作志 (N5)：按年按辖区统计
stats = {}
for y in (2023, 2024):
    for dname in DIST:
        cs = [c for c in cases if c["y"] == y and c["dist"] == dname]
        cnt = {}
        for c in cs: cnt[c["type"]] = cnt.get(c["type"], 0) + 1
        stats[(y, dname)] = cnt
        lines = "；".join(f"{k}{v}起" for k, v in sorted(cnt.items()))
        t = (f"{CITY}公安工作志·{y}年卷·{dname}篇\n\n{y}年，{dname}公安机关在市局党委领导下，围绕平安建设目标开展工作。"
             f"全年本卷收录{dname}典型警情共{len(cs)}起，其中{lines}。\n\n"
             f"{para(2500,'zhi')}\n\n大事记：{y}年{R.randint(1,12)}月，{dname}开展“护航”专项行动。{para(800,'zhi')}")
        add("N5", f"{CITY}公安工作志{y}年{dname}篇", "地方公安工作志", t)
# 重点人员信息（系列案嫌疑人）
for s in series:
    t = (f"重点人员信息登记表\n\n姓名：{s['suspect']}（化名）\n类别：多次作案人员\n惯用手法：{s['mo']}\n"
         f"备注：曾在本市多个辖区作案，具体案件见刑侦部门卷宗。\n\n{para(300,'case')}")
    add("N5", f"重点人员-{s['suspect']}", "重点人员信息", t)
# 公安文献资料
for k in range(80 - 8 - 30):
    topic = R.choice(["电动自行车盗窃防控", "电信网络诈骗治理", "社区警务改革", "视频侦查技术", "入室盗窃发案规律", "公安情报研判", "警务大数据应用"])
    t = (f"{topic}问题研究\n\n摘要：本文结合{CITY}近年实践，讨论{topic}的现状与对策。\n\n一、问题的提出\n" + filler(5) +
         "\n\n二、现状分析\n" + filler(6) + "\n\n三、对策建议\n" + filler(6) + "\n\n四、结语\n" + filler(3))
    add("N5", f"{topic}问题研究-{k+1}", "公安文献资料", t)

# ---------------- 问题 ----------------
Q = []
def addq(cat, q, a, ev_nodes, ev_docs, need_img=False):
    Q.append(dict(qid=f"Q{len(Q)+1:03d}", category=cat, question=q, answer=a, evidence_nodes=sorted(set(ev_nodes)),
                  evidence_docs=ev_docs, need_image=need_img))

pool = [c for c in cases]
R.shuffle(pool)
# 1 案件信息提取
cands = [c for c in pool if c["amount"] and not c["img_scene"]]
for c in cands[:24]:
    kind = R.choice(["amount", "time", "officer"])
    if kind == "amount":
        addq("案件信息提取", f"警情通报{c['cid']}中，报警人陈述的涉案财物损失价值是多少？", f"约{c['amount']}元。", [c["node"]], [c["doc_alert"]])
    elif kind == "time":
        addq("案件信息提取", f"警情通报{c['cid']}所述警情发生的时间和地点是什么？", f"{dt(c)}，{c['dist']}{c['street']}{c['lm']}附近。", [c["node"]], [c["doc_alert"]])
    else:
        addq("案件信息提取", f"警情通报{c['cid']}由哪位民警负责跟进？作案人采用了什么手法？", f"由民警{c['officer']}负责跟进；作案人系{c['mo']}作案。", [c["node"]], [c["doc_alert"]])
# 2 法律条文匹配（警情+规范）
used = set(x["evidence_docs"][0] for x in Q)
cands = [c for c in pool if c["doc_alert"] not in used and c["type"] not in ("交通肇事逃逸", "寻衅滋事") and c["amount"] is not None]
for c in cands[:24]:
    art = CTYPES[c["type"]]["art"]
    rule = "按刑事案件立案侦查" if c["crim"] else "处拘留（行政处罚）"
    addq("法律条文匹配", f"依据{REG_NAME}，警情通报{c['cid']}中的行为应适用第几条？按该条规定应如何处理？",
         f"适用第{art}条（{c['type']}）；涉案价值{c['amount']}元，按该条规定应{rule}。", [c["node"], "N4"], [c["doc_alert"], f"N4:art{art}"])
    used.add(c["doc_alert"])
# 3 案情关联分析（系列案）
for s in series[:24]:
    cs = [c for c in cases if c.get("series") == s["sid"]]
    c0 = cs[0]
    others = [c for c in cs[1:]]
    addq("案情关联分析", f"警情通报{c0['cid']}的犯罪嫌疑人还涉及哪些其他警情？这些案件的共同作案手法是什么？",
         f"犯罪嫌疑人为{s['suspect']}，还涉及" + "、".join(c["cid"] for c in others) + f"；共同作案手法为{s['mo']}。",
         [c["node"] for c in cs] + ["N3"], [c["doc_alert"] for c in cs] + [c["doc_case"] for c in cs])
# 4 图文证据互证（仅图像中的信息）
cands = [c for c in pool if c["img_scene"]]
k4 = 0
for c in cands:
    if k4 >= 24: break
    if c["plate"]:
        addq("图文证据互证", f"警情通报{c['cid']}附图中的嫌疑车辆是什么颜色、车牌号是多少？",
             f"{c['vcolor']}{c['vtype']}，车牌号{c['plate']}。", [c["node"]], [c["doc_alert"]], True)
    else:
        addq("图文证据互证", f"根据警情通报{c['cid']}的附图，可疑人员的衣着特征是什么？监控点位在哪里？",
             f"可疑人员穿{c['cloth']}；监控点位为{c['street']}{c['lm']}。", [c["node"]], [c["doc_alert"]], True)
    k4 += 1
# 5 跨节点协同查询（警情N1/N2 + 卷宗N3 [+ 图像/规范]）
cands = [c for c in pool if c["doc_case"] and c.get("series") is None]
for c in cands[:24]:
    kind = R.choice(["outcome", "evid", "days"])
    if kind == "outcome" or (kind == "evid" and not c["img_evid"]):
        res = c["outcome"] + ("" if c["crim"] else f"，拘留{c['detain_days']}日")
        addq("跨节点协同查询", f"{dt(c,False)}发生在{c['dist']}{c['street']}的{c['type']}警情（{c['cid']}），犯罪嫌疑人是谁？最终如何处理？",
             f"犯罪嫌疑人为{c['suspect']}，于{c['clear_date']}被抓获，{res}。", [c["node"], "N3"], [c["doc_alert"], c["doc_case"]])
    elif kind == "evid":
        addq("跨节点协同查询", f"警情通报{c['cid']}所涉案件的卷宗中提取的证物编号和名称是什么？犯罪嫌疑人是谁？",
             f"证物编号{c['evid']}，名称为{c['evid_item']}；犯罪嫌疑人为{c['suspect']}。", [c["node"], "N3"], [c["doc_alert"], c["doc_case"]], True)
    else:
        addq("跨节点协同查询", f"警情通报{c['cid']}的报警时间与犯罪嫌疑人被抓获的时间分别是什么？",
             f"报警时间为{dt(c)}，犯罪嫌疑人{c['suspect']}于{c['clear_date']}被抓获。", [c["node"], "N3"], [c["doc_alert"], c["doc_case"]])

assert len(Q) == 120, len(Q)
for n, ds in docs.items():
    json.dump(ds, open(f"{OUT}/{n}/docs.json", "w"), ensure_ascii=False, indent=1)
json.dump(Q, open(f"{OUT}/questions.json", "w"), ensure_ascii=False, indent=1)
json.dump(dict(cases=cases, series=series), open(f"{OUT}/world.json", "w"), ensure_ascii=False, indent=1, default=str)
tot = sum(len(d["text"]) for ds in docs.values() for d in ds)
print("docs", {n: len(d) for n, d in docs.items()}, "total", sum(len(d) for d in docs.values()), "chars", tot,
      "images", sum(len(d["images"]) for ds in docs.values() for d in ds))
from collections import Counter
print(Counter(q["category"] for q in Q), Counter(len(q["evidence_nodes"]) for q in Q))

