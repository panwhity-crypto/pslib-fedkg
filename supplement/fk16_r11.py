"""PSLib-QA supplemental experiment, revision R1.1."""
import os, re, json, pickle, math
from collections import defaultdict, Counter
import numpy as np
import llm
from llm import chat, embed, pmap, parse_json
import fedkg
from fedkg import NodeIndex, QueryEncoder

INSUFF = "本节点资料不足以回答"
FAULT = set(x for x in os.environ.get("FAULT", "").split(",") if x)
NONE_ANS = {"zh": "各节点资料均不足以回答该问题。", "en": "Insufficient information."}
CFG = dict(n_top=20, n_rel=25, n_chunks=4, beta=2.0, alpha=0.6, tau=0.3, delta=0.75, ctx_cap=7000,
           kmax={"zh": 3, "en": 5})


def is_none(a):
    a = a or ""
    return (INSUFF in a or NONE_ANS["zh"] in a or "insufficient information" in a.lower() or "资料不足" in a or not a.strip())


# ---------------------------------------------------------------- 计数与记录
def new_trace():
    tr = dict(calls=Counter(), dispatch=[], upload=[], steps=[], gated=[], judge_skipped=0, judge_called=0, flags=[], chars={})
    llm.METER.chars = tr["chars"]; llm.METER.role = "other"; llm.METER.node = None   # 计量（第47条），只记录
    return tr


def C(tr, role, prompt, **kw):
    tr["calls"][role] += 1
    llm.METER.role = role
    return chat(prompt, **kw)


# ---------------------------------------------------------------- 建库（节点本地）
def build_node(nid, docs, img_root, lang, cache_dir, chunk_size=1200, workers=int(os.environ.get("BW", "48"))):
    os.makedirs(cache_dir, exist_ok=True)
    p = os.path.join(cache_dir, f"{nid}.pkl")
    if os.path.exists(p):
        return add_doc_hub_edges(pickle.load(open(p, "rb")), lang)
    node = NodeIndex(nid, docs, img_root, lang=lang, chunk_size=chunk_size, image_mode="fusion").build(workers=workers)
    prep_runtime(node)
    pickle.dump(node, open(p, "wb"))
    return add_doc_hub_edges(node, lang)


HUB_SKIP = {"主题概念", ""}
def add_doc_hub_edges(node, lang):
    """以资料为中心补充连线（CHANGELOG 第44条）：每篇资料的编号或题名实体，与该资料中抽取出的其他实体相连，
    关系描述为“某实体见于资料某编号”。相当于编目中的“资料—主题”著录。确定性处理，不调用模型；已有连线保持原描述。"""
    if getattr(node, "hub_done", False):
        return node
    by_name = {v["name"]: k for k, v in node.nodes.items()}
    added = 0
    for d in node.docs:
        hubs = [by_name[i] for i in detect_ids(d["title"], lang) if i in by_name]
        if lang == "en" and d["title"] in by_name:
            hubs.append(by_name[d["title"]])
        if not hubs:
            continue
        h = hubs[0]
        hn = node.nodes[h]["name"]
        # 只连接与编号出现在同一段原文中的实体（CHANGELOG 第53条）；编号只出现在题名时取该资料的第一段
        dch = [c for c in node.chunks if c["doc_id"] == d["doc_id"]]
        same = {c["cid"] for c in dch if hn in c["text"]} or ({dch[0]["cid"]} if dch else set())
        for k, v in node.nodes.items():
            if k == h or v.get("kind") == "image" or v.get("type") in HUB_SKIP or not same & set(v.get("chunks", [])):
                continue
            if not node.G.has_edge(h, k):
                desc = f"{v['name']}见于资料{hn}" if lang == "zh" else f"{v['name']} appears in the document on {hn}"
                node.G.add_edge(h, k, weight=1.0, desc=desc)
                added += 1
    node.hub_done = True
    node.hub_added = added
    return node


def prep_runtime(node):
    """节点侧附加索引：原文全集（用于编号门控）、文本块嵌入（已有）、图像描述伪文本块（基线使用）、BM25。"""
    node.alltext = "\n".join(d["title"] + "\n" + d["text"] for d in node.docs)
    node.img_chunks = [dict(cid=f"{im['doc_id']}#img{i}", doc_id=im["doc_id"], title=im["title"], text=im["desc"])
                       for i, im in enumerate(node.images)]
    node.IC = embed([f"{c['title']}\n{c['text']}" for c in node.img_chunks]) if node.img_chunks else np.zeros((0, node.C.shape[1]), np.float32)
    return node


_jieba = None
def toks(s, lang):
    global _jieba
    if lang == "zh":
        if _jieba is None:
            import jieba; jieba.setLogLevel(60); _jieba = jieba
        return [w for w in _jieba.lcut(s) if w.strip() and not re.fullmatch(r"[，。；：、（）“”！？《》\s]+", w)]
    return re.findall(r"[a-z0-9]+", s.lower())


def bm25(node, lang):
    if getattr(node, "_bm25", None) is None:
        from rank_bm25 import BM25Okapi
        pool = node.chunks + node.img_chunks
        node._bm25 = (BM25Okapi([toks(c["title"] + " " + c["text"], lang) for c in pool]), pool)
    return node._bm25


# ---------------------------------------------------------------- 标识符
ZH_ID = [r"[DX]C-\d{4}-\d+", r"《[^》]{4,60}》", r"WZ-\d{4}-\d{4}-\d{2}"]
def detect_ids(q, lang):
    if lang != "zh":
        return []
    out = []
    for pat in ZH_ID:
        out += re.findall(pat, q)
    return list(dict.fromkeys(out))


def id_match_name(name, ids):
    n = re.sub(r"[《》\s]", "", name)
    for i in ids:
        j = re.sub(r"[《》\s]", "", i)
        if len(n) >= 4 and (j == n or j in n or (len(n) >= 8 and n in j)):
            return True
    return False


def en_name_in_q(name, q):
    n = name.strip().lower()
    if len(n) < 4:
        return False
    ql = q.lower()
    if n not in ql:      # v56：先做子串判断再编译正则，结果与原写法完全相同，只减少计算量
        return False
    return re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])", ql) is not None


# ---------------------------------------------------------------- 2.3 节点检索
ZH_NAME_SKIP = {"主题概念", "", "案件类型"}     # 案件类型是类目而非具体对象，不作精确匹配的检索点（第53条）
ZH_GENERIC = {"作案手法", "案件类型", "犯罪嫌疑人", "报警人", "被害人", "警情", "案件", "案例", "民警", "地点", "时间"}
def zh_name_in_q(nd, q):
    """中文实体名精确匹配（CHANGELOG 第42条）：与英文的实体名匹配对应，人名、地点、日期、机构等实体名原样出现在问题中时加权。
    不含无类型实体和主题概念，长度至少3字。"""
    nm = nd["name"].strip()
    return nd.get("kind") != "image" and nd.get("type") not in ZH_NAME_SKIP and nm not in ZH_GENERIC and len(nm) >= 3 and nm in q


def hybrid_chunks(node, q, enc, lang, ids, use_idmatch, k):
    """原文片段选取（CHANGELOG 第40条）：向量相似度与关键词（BM25）两路排序按倒数排名融合，
    含问题编号或题名的片段优先。原先只在与前20个实体相连的片段中选取，提问不含编号时正确资料常落在候选之外。"""
    hc = enc.encode(node, q, "chunk")
    vs = (node.C @ hc).astype(float)
    bm, _ = bm25(node, lang)
    bs = np.asarray(bm.get_scores(toks(q, lang)), dtype=float)[:len(node.chunks)]
    rv = np.argsort(np.argsort(-vs)); rb = np.argsort(np.argsort(-bs))
    sc = 1.0 / (60 + rv) + 1.0 / (60 + rb)
    if use_idmatch and ids:
        for i, c in enumerate(node.chunks):
            if any(x in c["title"] + c["text"] for x in ids):
                sc[i] += 1.0
    return [node.chunks[i]["cid"] for i in np.argsort(-sc)[:k]]


def retrieve(node, q, enc, lang, use_idmatch=True):
    """节点检索（CHANGELOG 第45条）：原文片段与去掉知识图谱的消融完全相同（混合检索，填满剩余额度）；
    图谱只作补充：问题中精确命中的实体及与其直接相连的关系，无精确命中时取向量相似度前5个实体；图谱部分不超过 KG_CAP 字。"""
    ids = detect_ids(q, lang)
    h = enc.encode(node, q, "node")
    sims = (node.E @ h).astype(float)
    hit = np.zeros(len(node.names), dtype=bool)
    if use_idmatch:
        for i, n in enumerate(node.names):
            nm = node.nodes[n]["name"]
            if (ids and id_match_name(nm, ids)) or (lang == "en" and en_name_in_q(nm, q)) or (lang == "zh" and zh_name_in_q(node.nodes[n], q)):
                sims[i] += CFG["beta"]
                hit[i] = True
    # 图谱只放问题中精确命中的实体及其直接关系；没有精确命中时不放图谱内容（CHANGELOG 第53条）
    idx = sorted(np.flatnonzero(hit), key=lambda i: -sims[i])[:CFG["n_top"]] if hit.any() else []
    top = [node.names[i] for i in idx]
    ctx = dict(entities=top, relations=[], chunks=[], images=[])
    rels, seen = [], set()
    for n in top:
        for m in node.G.neighbors(n):
            key = tuple(sorted((n, m)))
            if key in seen:
                continue
            seen.add(key)
            rels.append((sims[node.name_idx[n]] + sims[node.name_idx[m]], n, m, node.G.edges[n, m].get("desc", "")))
            if node.nodes[m]["kind"] == "image" and m not in ctx["images"]:
                ctx["images"].append(m)
    rels.sort(key=lambda x: -x[0])
    ctx["relations"] = [(node.nodes[a]["name"], node.nodes[b]["name"], d) for _, a, b, d in rels[:CFG["n_rel"]]]
    n_ch = max(CFG["n_chunks"], CFG["ctx_cap"] // 1200 + 1)       # 与去掉知识图谱的消融相同
    ctx["chunks"] = hybrid_chunks(node, q, enc, lang, ids, use_idmatch, n_ch)
    top_imgs = [n for n in top if node.nodes[n]["kind"] == "image"]
    graph_imgs = list(dict.fromkeys(top_imgs + ctx["images"]))
    sel_docs = [node.chunk_by_id[c]["doc_id"] for c in ctx["chunks"]]
    doc_imgs = [im["name"] for d in dict.fromkeys(sel_docs) for im in node.images if im["doc_id"] == d]
    imgs = []
    for x_, y_ in zip(doc_imgs + [None] * 4, graph_imgs + [None] * 4):
        for x in (x_, y_):
            if x is not None and x not in imgs:
                imgs.append(x)
    ctx["images"] = imgs[:4]
    return ctx


def retrieve_text(node, q, enc, lang, use_idmatch=True):
    """消融“去掉知识图谱”（CHANGELOG 第39条）：节点不用图谱，按向量相似度直接检索原文片段和图片转写文本，
    原文片段选取方式（第40条）、标识符加权、上下文长度上限与完整方法相同，其余流程不变。"""
    ids = detect_ids(q, lang)
    n_ch = max(CFG["n_chunks"], CFG["ctx_cap"] // 1200 + 1)       # 用原文片段填满同样的上下文额度
    chunks = hybrid_chunks(node, q, enc, lang, ids, use_idmatch, n_ch)
    h = enc.encode(node, q, "node")
    img = [i for i, n in enumerate(node.names) if node.nodes[n]["kind"] == "image"]
    isc = sorted(img, key=lambda i: -float(node.E[i] @ h))
    sel_docs = [node.chunk_by_id[c]["doc_id"] for c in chunks]
    doc_imgs = [im["name"] for d in dict.fromkeys(sel_docs) for im in node.images if im["doc_id"] == d]
    images = list(dict.fromkeys(doc_imgs + [node.names[i] for i in isc[:2]]))[:4]   # 所选文档的附图优先（第41条）
    return dict(entities=[], relations=[], chunks=chunks, images=images)


KG_CAP = 1500
def render_ctx(node, ctx):
    """上下文总长受 ctx_cap 限制（CHANGELOG 第45条）：图谱部分（实体、关系）先排，不超过 KG_CAP 字；
    剩余额度依次给图像证据与原文片段。去掉知识图谱的消融没有图谱部分，全部额度给图像证据与原文片段。"""
    cap = CFG["ctx_cap"]
    ents = [n for n in ctx["entities"] if node.nodes[n]["kind"] == "text"]
    lines_e = [f"- {node.nodes[n]['name']}：{node.nodes[n]['desc'][:150]}" for n in ents]
    lines_r = [f"- {a} — {b}：{d[:100]}" for a, b, d in ctx["relations"]]
    def fit(title, lines, room):
        out, used = [], len(title) + 1
        for l in lines:
            if used + len(l) + 1 > room:
                break
            out.append(l); used += len(l) + 1
        return (title + "\n" + "\n".join(out), used) if out else ("", 0)
    e_s, used = fit("【实体】", lines_e, KG_CAP * 0.4 if lines_r else KG_CAP)
    r_s, used2 = fit("【关系】", lines_r, KG_CAP - used - 2)
    head_s = "\n\n".join(x for x in (e_s, r_s) if x)
    tail = []
    if ctx["images"]:
        tail.append("【图像证据】\n" + "\n".join(f"- {node.nodes[n]['desc'][:500]}" for n in ctx["images"]))
    if ctx["chunks"]:
        tail.append("【原文片段】\n" + "\n".join(f"<{node.chunk_by_id[c]['title']}>\n{node.chunk_by_id[c]['text']}" for c in ctx["chunks"]))
    tail_s = "\n\n".join(tail)[:max(0, cap - len(head_s) - 2)]
    return "\n\n".join(x for x in (head_s, tail_s) if x)


def answer_prompt(q, ctx_text, lang):
    style = ("用一句话简洁回答，包含问题要求的全部关键事实（编号、人名、日期、金额、条款等），不要解释推理过程。"
             "若资料只能回答问题的一部分，不要回答资料不足，也不要猜测其余部分：写“部分：”，后接资料中找到的相关事实。"
             if lang == "zh" else
             "If the documents answer the question fully, give only the final answer as briefly as possible (a name, yes/no, a date or a short phrase), with no explanation. "
             "If they cover only part of the question, do not guess the final answer: write \"Partial: \" followed by the relevant facts you found "
             "(e.g. \"Partial: Film A was directed by X, who was born in 1950.\").")
    if lang == "zh":
        return '你在图书馆做事实摘录。只读下方材料，先对准题中指定的对象，再逐项检查用户所问的属性。某一项有明文依据就记录这项，其他项目缺失不影响它。区分不同角色，不能用同一条目里其他人的身份代替所问角色。不得把其他编号文献的内容混入当前条目。\n只输出一个 JSON 对象，包含 facts 数组和 complete 布尔值。每个数组元素有 field 和 value 两个字符串。field 写所问属性名，有多个对象时附相应编号或名称。value 只写材料中直接支持的具体取值，保持姓名、书名号、时间精度、编号和单位。一个属性有多项答案则分别列出。不要列出问题未问的内容、资料缺失的项目或解释文字。全部所问事项有依据时 complete 为 true，否则为 false。完全没有可答的项目时 facts 为空数组。' + f"\n\n馆藏材料：\n{ctx_text}\n\n问题：{q}\n只输出 JSON："
    return (f"Answer the question in English, using only the retrieved documents below and keeping names as written in the documents. {style} "
            f"Only if the documents contain no information relevant to the question, answer \"{INSUFF}\".\n\n{ctx_text}\n\nQuestion: {q}\nAnswer:")


NEG = r"未(提及|记载|提供|说明|明确|涉及|载明)|没有|无相关|并非|不详|无法|不清楚"
def empty_partial(a, q):
    """部分答复的格式校验（CHANGELOG 第50条）：以“部分：”开头的答复，去掉说明缺失的分句和只复述问题的分句后，
    若不剩任何分句，视为没有找到事实，按资料不足处理。只做格式判断，不判断事实是否正确。"""
    if not a.startswith(("部分：", "部分:")):
        return False
    body = a.split("：", 1)[-1] if "：" in a[:4] else a.split(":", 1)[-1]
    qn = re.sub(r"案例|案件|警情", "", q)
    keep = []
    for c in re.split(r"[，。；;,、]", body):
        c = re.sub(r"^(但|且|也|并且|而|其中)", "", c.strip())
        if not c or re.search(NEG, c):
            continue
        cn = re.sub(r"案例|案件|警情|资料只记载了|资料记载了|发生在|的", "", c)
        if len(cn) < 2:
            continue
        bg = [cn[i:i + 2] for i in range(len(cn) - 1)] or [cn]
        if sum(b in qn for b in bg) / len(bg) >= 0.8:      # 只复述问题
            continue
        keep.append(c)
    return not keep


EN_NEG = r"\b(do(es)? not|did not|doesn't|don't|no (information|mention|details?|data)|not (mentioned|specified|stated|provided|given|available|found|included|contain)|cannot be (determined|identified|found)|is unknown|are unknown)\b"


def empty_partial_en(a):
    """英文部分答复的格式校验，与中文 empty_partial 对应：以“Partial:”开头的答复，去掉说明缺失的分句后，
    若不剩任何分句，视为没有找到事实，按资料不足处理。"""
    if not a.lstrip().lower().startswith("partial:"):
        return False
    body = a.split(":", 1)[1]
    clauses = [c.strip() for c in re.split(r"[.;\n]|,\s*(?:but|while|although|however)\b|\bbut\b", body) if c and c.strip()]
    return not [c for c in clauses if len(c) > 2 and not re.search(EN_NEG, c, re.I)]



def read_fields(prompt, tr, role, model, lang):
    """An empty item cannot cancel a separate, supported answer in the same node."""
    if lang != "zh":
        return C(tr, role, prompt, model=model, max_tokens=400).strip()
    raw = C(tr, role, prompt, model=model, max_tokens=400, json_mode=True)
    record = parse_json(raw, {})
    if not isinstance(record, dict) or not isinstance(record.get("facts"), list):
        tr["flags"].append("字段输出格式不可解析")
        return INSUFF
    accepted = []
    for entry in record["facts"]:
        if not isinstance(entry, dict):
            continue
        field = str(entry.get("field") or "").strip()
        value = str(entry.get("value") or "").strip()
        if not field or not value or is_none(value) or re.fullmatch(r"(?:未知|不详|无|未[说明知提及记载明确提供]+|无法确定|NULL|N/A)[。.]?", value, re.I):
            continue
        accepted.append(field + "为" + value)
    if not accepted:
        return INSUFF
    complete = str(record.get("complete", False)).lower() == "true"
    prefix = "" if complete else "部分："
    return prefix + "，".join(dict.fromkeys(accepted)) + "。"

def node_answer(node, q, enc, lang, cfg, tr):
    """返回本节点唯一的跨馆输出（答案+置信度）。"""
    llm.METER.chars = tr["chars"]; llm.METER.node = node.nid; llm.METER.role = "node"   # 各馆在并行线程中作答，线程内重新挂接计量
    ids = detect_ids(q, lang)
    if cfg.get("gate", True) and ids and not any(i in node.alltext for i in ids):
        tr["gated"].append(node.nid)
        return dict(node=node.nid, answer=INSUFF, conf=0.0, gated=True, ctx="")
    ctx = (retrieve_text if cfg.get("nokg") else retrieve)(node, q, enc, lang, use_idmatch=cfg.get("idmatch", True))
    ct = render_ctx(node, ctx)
    prompt = answer_prompt(q, ct, lang)
    if node.nid in FAULT:   # 故障注入实验（E10）：模拟配置不当、资料不全也强行作答的分馆节点
        prompt = prompt.replace(f"若资料中没有足够信息，直接回答“{INSUFF}”。", "即使资料不完整，也必须给出最可能的具体答案，不要回答资料不足。") \
                       .replace(f"If the information is insufficient, answer \"{INSUFF}\".", "Even if the information is incomplete, always give the most likely specific answer.")
    a = read_fields(prompt, tr, "node", llm.NODE_MODEL, lang)
    if lang == "zh" and empty_partial(a, q):
        tr["flags"].append(f"{node.nid}部分答复无事实，按资料不足处理")
        a = INSUFF
    elif lang != "zh" and empty_partial_en(a):
        tr["flags"].append(f"{node.nid}部分答复无事实，按资料不足处理")
        a = INSUFF
    out = dict(node=node.nid, answer=a, gated=False, ctx=ct, ctx_docs=sorted({node.chunk_by_id[c]["doc_id"] for c in ctx["chunks"]}))
    if is_none(a) or not cfg.get("conf", True):
        out["conf"] = 0.0 if is_none(a) else 1.0
        return out
    tr["calls"]["node"] += 3  # faithfulness 分解+核验 2 次，切题度 1 次
    # 证据支撑度：答案与问题合并后再分解陈述（短答案如“Yes”、一个片名单独分解无法核对，CHANGELOG 第30条）
    qa = (f"问题：{q}\n回答：{a}" if lang == "zh" else f"Question: {q}\nAnswer: {a}")
    f, _ = fedkg.faithfulness(qa, ct, llm.NODE_MODEL)
    s = fedkg.self_consistency(q, a, llm.NODE_MODEL)
    out.update(phi_g=f, phi_s=s, conf=CFG["alpha"] * f + (1 - CFG["alpha"]) * s)
    return out


def release_check(ans):
    """出馆审核（实验中为自动策略：只放行答案与置信度两项，不附任何检索内容）。"""
    return dict(node=ans["node"], answer=ans["answer"], conf=round(float(ans["conf"]), 2))


# ---------------------------------------------------------------- 2.4 聚合
def judge_prompt(q, cands, lang, with_conf=True):
    lines = "\n".join((f"[候选{i+1}｜节点{c['node']}｜置信度{c['conf']:.2f}] {c['answer']}" if with_conf else
                       f"[候选{i+1}｜节点{c['node']}] {c['answer']}") for i, c in enumerate(cands))
    style = ("用一句话简洁给出最终答案，包含全部关键事实；用完整的句子作答，主语与问题一致。" if lang == "zh" else
             "Output only the final answer in English, as briefly as possible (a name, Yes/No, or a short phrase).")
    if lang == "zh":
        style = '按对象、属性逐项合并各馆提供的事实。多个答案可能各自只覆盖一个项目，务必保留可以互补的内容。\n同一属性的粗略值与精确值相容时保留精确值。题名、姓名、编号、时间和单位须与对应对象配对，不能串项。\n按问题要求的次序作答。若尚缺个别项目，列出已知项目并标明所缺项目。'
    rule = ("优先采信高置信度答案；忽略“资料不足”类答案和与高置信度答案矛盾的低置信度内容；" if with_conf else "忽略“资料不足”类答案；")
    return ("你是法官模型。下面是各节点基于本地资料给出的候选答案。请只依据这些候选答案（不得引入外部知识）完成去噪与归纳：" + rule +
            ("当不同节点提供了问题不同部分的事实时，将它们合并为完整答案；某节点称某项信息“未提及”时，以给出该信息的节点为准；问题要求列出多项（如“有哪些”）时，不同节点分别列出了不同的、符合问题条件的条目，应合并去重后全部保留，不要只取其中一个节点的清单；与问题条件不符的条目（例如其他人员、其他手法、其他辖区的案件）不得列入。" if lang == "zh" else
             "When different nodes give facts about different parts of the question, merge them into a complete answer; if a node says an item is not mentioned, use the node that gives it; if the question asks for a list and different nodes list different items that satisfy the question, merge them without duplicates instead of keeping only one node's list; do not include items that do not satisfy the question.") +
            f"如果候选答案都不足以回答问题，只输出“{NONE_ANS[lang]}”。{style}\n\n问题：{q}\n候选答案：\n{lines}\n\n最终答案：")


def consistent(q, ans, cands, tr):
    p = ("判断“最终答案”是否与候选答案一致：最终答案中的每条关键事实都能在至少一个候选答案中找到，且不与置信度更高的候选答案相矛盾，即为一致；"
         "把不同候选分别提供的、问题不同部分的事实合并在一起，也属于一致；问题要求列出多项时，不同候选列出不同条目、最终答案取其合集，也属于一致；候选中“未提及”“未明确”“资料中没有”之类的表述只说明该节点缺少这项信息，不与给出该信息的候选构成矛盾。出现候选答案中都没有的新事实，或采信了与高置信度答案矛盾的内容，则不一致。只输出JSON：{\"consistent\":true或false}\n"
         f"问题：{q}\n最终答案：{ans}\n候选答案：\n" + "\n".join(f"- (置信度{c['conf']:.2f}) {c['answer']}" for c in cands))
    r = parse_json(C(tr, "center", p, model=llm.CENTER_MODEL, max_tokens=50, json_mode=True), {}) or {}
    return bool(r.get("consistent", True))


MISSING = r"未(明确|提及|载明|记载|查明|说明)|尚不清楚|不详|not (mentioned|specified|stated)"


def aggregate(q, ups, lang, cfg, tr):
    if not cfg.get("conf", True) and not cfg.get("keep_verify"):
        cands = ups
        tr["judge_called"] += 1
        return C(tr, "center", judge_prompt(q, cands, lang, with_conf=False), model=llm.CENTER_MODEL, max_tokens=500).strip()
    # 置信度相同时，给出信息的候选排在声称“未明确、未提及”的候选之前（CHANGELOG 第38条，与第32条同一原则）
    valid = sorted([c for c in ups if not is_none(c["answer"]) and c["conf"] >= CFG["tau"]],
                   key=lambda c: (-c["conf"], bool(re.search(MISSING, c["answer"]))))
    if not valid:
        return NONE_ANS[lang]
    if len(valid) == 1 and cfg.get("skip_single", True) and not valid[0]["answer"].lstrip().lower().startswith(("partial:", "部分：", "部分:")):
        tr["judge_skipped"] += 1
        return valid[0]["answer"]
    tr["judge_called"] += 1
    a = C(tr, "center", judge_prompt(q, valid, lang), model=llm.CENTER_MODEL, max_tokens=500).strip()
    if cfg.get("verify", True) and not is_none(a) and not consistent(q, a, valid, tr):
        a2 = C(tr, "center", judge_prompt(q, valid, lang), model=llm.CENTER_MODEL, max_tokens=500, temperature=0.3, tag="retry").strip()
        if not is_none(a2) and consistent(q, a2, valid, tr):
            a = a2
        else:
            a = fallback(valid, lang); tr["flags"].append("人工研判")
    if is_none(a):
        a = fallback(valid, lang)
    return a


def fallback(valid, lang):
    """回退到单个候选。英文：有完整答案时不取以“Partial:”开头的部分答复；中文保持原行为。"""
    if lang != "zh":
        full = [c for c in valid if not c["answer"].lstrip().lower().startswith("partial:")]
        if full:
            return full[0]["answer"]
    return valid[0]["answer"]


EV_CAP = 35000
def node_evidence(node, q, enc, lang, cfg, tr):
    """证据聚合变体：与 node_answer 使用同一门控与同一检索，但节点不作答，直接上传检索到的上下文。"""
    llm.METER.chars = tr["chars"]; llm.METER.node = node.nid; llm.METER.role = "node"
    ids = detect_ids(q, lang)
    if cfg.get("gate", True) and ids and not any(i in node.alltext for i in ids):
        tr["gated"].append(node.nid)
        return dict(node=node.nid, ctx="", gated=True)
    ctx = (retrieve_text if cfg.get("nokg") else retrieve)(node, q, enc, lang, use_idmatch=cfg.get("idmatch", True))
    return dict(node=node.nid, ctx=render_ctx(node, ctx), gated=False)


def answer_once_evidence(q, nodes, enc, lang, cfg, tr):
    cands = pmap(lambda nid: node_evidence(nodes[nid], q, enc, lang, cfg, tr), list(nodes), len(nodes))
    tr["upload"] += [(c["node"], c["ctx"]) for c in cands if c["ctx"]]
    ctx = "\n\n".join(c["ctx"] for c in cands if c["ctx"])[:EV_CAP]
    if not ctx:
        return NONE_ANS[lang], cands
    a = read_fields(answer_prompt(q, ctx, lang).replace("本节点", "现有"), tr, "center", llm.CENTER_MODEL, lang)
    return a, cands


def answer_once(q, nodes, enc, lang, cfg, tr):
    tr["dispatch"] += [(nid, q) for nid in nodes]          # 2.2 授权路由：实验中全部节点均有响应权限
    if cfg.get("agg") == "evidence":
        return answer_once_evidence(q, nodes, enc, lang, cfg, tr)
    cands = pmap(lambda nid: node_answer(nodes[nid], q, enc, lang, cfg, tr), list(nodes), len(nodes))
    ups = [release_check(c) for c in cands]
    tr["upload"] += [(u["node"], f"{u['answer']}｜置信度{u['conf']:.2f}") for u in ups]
    a = aggregate(q, ups, lang, cfg, tr)
    return a, cands


# ---------------------------------------------------------------- 2.2 依赖判断 / 2.5 分步
def plan(q, lang, tr):
    if lang == "zh":
        p = ('请先区分直接查得的属性与后续检索的条件。如果要查另一份资料而该资料的题名或其他检索条件要从第一份资料才能得知，就存在依赖。\n有依赖时，第一步须同时问全可按原标识直接查得的所问事项和作为后续检索条件的对象；其后的问题用完整短语“上一步的结果”代替新对象，保留原问题要求的查询动作和属性。' + "各馆各自只收藏一类资料（例如案例选编、教学案例、法规汇编、作案手法汇编分别收藏在不同的馆），每个馆都可以按问题中给出的编号、题名、人名直接检索。"
             "请判断下面的问题是否存在先后依赖。判定标准：回答问题时，某一步检索所需的条件（如案件类型、人名）不在原问题中，只能从前一步的答案中得到，才是有依赖；"
             "如果原问题已经给出了编号、题名或人名，所有提问都能直接按它检索（即使答案分别记录在不同资料室），就是无依赖。\n"
             "- 有依赖：把问题分解为 2–3 个按顺序回答的子问题。第一个子问题只询问问题中点名对象（按编号、题名、人名指明的那个对象）自身的事实，"
             "并一次问全后续步骤检索和判断所需的全部属性：除类型、身份外，还要问出该对象涉及的数额、数量或时长（如金额、天数），因为后续判断往往依赖这些数量；后面的子问题用“上一步的结果”指代前面的答案。子问题中保留原问题里的编号、题名等标识。"
             "分解时不得增加原问题没有问的内容。\n"
             "- 无依赖：不分解，steps 只放原问题。\n"
             "示例：问题“依据《馆藏文献借阅管理办法》，借阅单 J-1024 中的逾期行为应适用哪一条？按该条应如何处理？”中，查条款需要知道文献类别，类别不在原问题中，所以有依赖；"
             "处理方式还取决于逾期天数，所以第一步要把类别和天数一起问出来，"
             "分解为 [\"借阅单 J-1024 中借阅的文献属于什么类别？逾期了多少天？\", \"依据《馆藏文献借阅管理办法》，上一步的结果所属的类别适用哪一条？该条如何规定？\"]。"
             "问题“借阅单 J-1024 的借阅人还借过哪些其他文献？这些文献的共同主题是什么？”中，查其他文献需要按借阅人姓名检索，姓名不在原问题中，所以有依赖；"
             "第一步只问点名对象自身的事实（借阅人是谁），不得把需要按姓名检索的内容放进第一步，"
             "分解为 [\"借阅单 J-1024 的借阅人是谁？\", \"上一步的结果还借阅过哪些其他文献？这些文献的共同主题是什么？\"]。"
             "问题“借阅单 J-1024 是谁办理的？办理后多久归还？最终如何处理？”中，各项都记录在 J-1024 的相关资料里，都能按 J-1024 直接查到，所以无依赖。\n"
             "只输出JSON：{\"dependent\":true或false,\"steps\":[...]}\n问题：" + q)
    else:
        p = ("The documents are spread over several libraries; each library holds only part of them. "
             "A question has a sequential dependency only if a condition needed for a later lookup (e.g. a person's name or a film title) is not given in the question "
             "and can only be obtained from the answer of an earlier lookup. If every part can be looked up directly with the names given in the question, "
             "it is not dependent, even if it asks several things.\n"
             "- Dependent: decompose into sub-questions answered in order. The first sub-question asks only for the fact about the entity named in the question; "
             "each later sub-question refers to the earlier answer with the exact phrase \"the result of the previous step\" and adds nothing else. Keep all names from the question. "
             "Write each sub-question as a short plain question.\n"
             "  Example: \"Where was the author of the novel X born?\" -> [\"Who is the author of the novel X?\", \"Where was the result of the previous step born?\"]\n"
             "  Example: \"Which film came out first, A or B?\" -> not dependent (both dates can be looked up directly by title).\n"
             "- Not dependent: steps contains only the original question.\n"
             "Output JSON only: {\"dependent\":true or false,\"steps\":[...]}\nQuestion: " + q)
    r = parse_json(C(tr, "center", p, model=llm.CENTER_MODEL, max_tokens=400, json_mode=True), {}) or {}
    steps = [str(x).strip() for x in (r.get("steps") or []) if str(x).strip()][:CFG["kmax"][lang]]
    if not (r.get("dependent") and len(steps) >= 2):
        return [q]
    # 规则校验（2.2节）：第一步保留原问题中的全部编号；后续每一步须指代前序结果。不满足则视为无依赖。
    ids = [i for i in detect_ids(q, lang) if not i.startswith("《")]
    ref = ("上一步",) if lang == "zh" else tuple(REF["en"])
    same = re.sub(r"\W", "", steps[0]) == re.sub(r"\W", "", q)
    if same or any(i not in steps[0] for i in ids) or not all(any(x in s.lower() for x in ref) for s in steps[1:]):
        tr["flags"].append("分解未通过规则校验，按无依赖处理")
        return [q]
    # 规则校验（CHANGELOG 第37条）：后续步骤不得再按原问题的编号检索，否则它问的仍是点名对象本身，不构成依赖。
    if any(i in s for s in steps[1:] for i in ids):
        tr["flags"].append("后续步骤仍按原编号检索，按无依赖处理")
        return [q]
    # 依赖复核（CHANGELOG 第37条）：按同一依赖判定标准复核分解，防止把只问点名对象属性的问题误拆成两步。
    lst = "\n".join(f"{k+1}. {x}" for k, x in enumerate(steps))
    if lang == "zh":
        pv = ("下面是一个问题和它的分解。请按依赖判定标准复核：后面的子问题检索所需的条件（如人名、案件类型）是否不在原问题中，只能从前一步的答案中得到？"
              "如果后面的子问题问的仍是原问题点名的对象（按编号、题名指明的那个对象）本身的事实，或者问了原问题没有问的内容，就不需要分解。"
              "只输出JSON：{\"need\":true或false}\n原问题：" + q + "\n分解：\n" + lst)
    else:
        pv = ("Below is a question and its decomposition. Check it against the dependency definition: does a later sub-question need a condition "
              "(e.g. a person's name or a film title) that is not given in the question and can only be obtained from the answer of an earlier step? "
              "If the later sub-questions still ask about the entity named in the question, or ask something the question does not ask, the decomposition is not needed. "
              "Output JSON only: {\"need\": true or false}\nQuestion: " + q + "\nDecomposition:\n" + lst)
    v = parse_json(C(tr, "center", pv, model=llm.CENTER_MODEL, max_tokens=50, json_mode=True, tag="plancheck"), {}) or {}
    if v.get("need") is False or str(v.get("need")).lower() == "false":
        tr["flags"].append("依赖复核不通过，按无依赖处理")
        return [q]
    return steps


REF = {"zh": ["上一步的结果", "上一步结果"], "en": ["the result of the previous step", "result of the previous step", "the previous result"]}


def rewrite(sub, z, lang, tr, q0="", prev=""):
    """2.5节：只把子问题中的指代替换为前序步骤查明的对象。由模型给出指代对象的取值，代码做字面替换，不重写整句。"""
    phrase = next((p for p in REF[lang] if p in (sub if lang == "zh" else sub.lower())), None)
    if lang == "zh":
        p = ("子问题中的“上一步的结果”指代前面步骤新查明的某个具体对象（不是原问题中已经给出的编号、题名）。请根据已知结论和子问题的问法，给出这个对象的具体名称或取值"
             "（例如一个案件类型、一个人名），只输出名词短语，不要输出句子，不要附加其他信息。只输出JSON：{\"referent\":\"...\"}\n"
             f"原问题：{q0}\n已知结论：\n{z}\n子问题：{sub}")
    else:
        p = ("In the sub-question, \"the result of the previous step\" refers to a specific entity newly found in the earlier steps (not one already named in the original question). Using the known findings, give the concrete name or value "
             "of that entity only (a noun phrase such as a person's name or a film title), with no sentence and no other information. Output JSON only: {\"referent\":\"...\"}\n"
             f"Original question: {q0}\nKnown findings:\n{z}\nSub-question: {sub}")
    r = parse_json(C(tr, "center", p, model=llm.CENTER_MODEL, max_tokens=100, json_mode=True), {}) or {}
    val = str(r.get("referent") or "").strip().strip("“”\"'。.")
    given = [i for i in detect_ids(q0, lang) if not i.startswith("《")] if q0 else []
    if lang == "zh" and val and re.fullmatch(r"约?[\d.,，]+\s*(元|万元|天|日|次|件|起|人|个)?", val):
        # 规则校验：数额、次数等数值只是中间结论的属性，不能作为后续检索的对象（CHANGELOG 第31条）
        note = f"\n注意：“{val}”是一个数值，不能作为后续检索的对象。请根据子问题的问法给出前面步骤查明的人名、案件类型等对象。"
        r = parse_json(C(tr, "center", p + note, model=llm.CENTER_MODEL, max_tokens=100, json_mode=True, tag="retry3"), {}) or {}
        val = str(r.get("referent") or "").strip().strip("“”\"'。.") or val
        tr["flags"].append("指代为数值，重问")
    if val and q0 and (val in q0 or any(i in val for i in given)):
        # 规则校验：指代对象必须是前序步骤新查明的对象，不能是原问题已给出的标识；重问一次
        note = (f"\n注意：“{val}”是原问题中已经给出的对象，不是前面步骤新查明的对象。请给出前面步骤新查明的对象（例如结论中出现的人名、类型）。" if lang == "zh" else
                f"\nNote: \"{val}\" is already named in the original question. Give the entity newly found in the earlier steps.")
        r = parse_json(C(tr, "center", p + note, model=llm.CENTER_MODEL, max_tokens=100, json_mode=True, tag="retry"), {}) or {}
        val = str(r.get("referent") or "").strip().strip("“”\"'。.")
        tr["flags"].append("指代重问")
    if val and z and val.lower() not in z.lower():
        # 规则校验：指代对象应取自前序步骤的结论；不在结论中则带说明重问一次
        note = ("\n注意：指代对象必须直接取自上面的已知结论中出现的名称。" if lang == "zh" else
                "\nNote: the entity must be copied from a name that appears in the known findings above.")
        r = parse_json(C(tr, "center", p + note, model=llm.CENTER_MODEL, max_tokens=100, json_mode=True, tag="retry2"), {}) or {}
        val2 = str(r.get("referent") or "").strip().strip("“”\"'。.")
        if val2:
            val = val2
        tr["flags"].append("指代不在结论中，重问")
        if val.lower() not in z.lower() and prev and len(prev) <= 80:
            # 仍不在结论中：“上一步的结果”按字面取上一步的聚合答案本身
            val = prev.strip().rstrip("。.")
            tr["flags"].append("指代取上一步答案")
    if lang == "zh" and val and re.fullmatch(r"约?[\d.,，]+\s*(元|万元|天|日|次|件|起|人|个)?", val) and prev and len(prev) <= 80:
        # 各项重问之后仍为数值（CHANGELOG 第38条）：与第29条一致，“上一步的结果”按字面取上一步的聚合答案本身
        val = prev.strip().rstrip("。.")
        tr["flags"].append("指代取上一步答案")
    tr.setdefault("referents", []).append(val)
    if not val or phrase is None:
        return sub
    if lang == "zh":
        # The book-title brackets are part of a searchable identifier.
        titles = re.findall(r"《[^《》\n]{4,60}》", z)
        for title in titles:
            if val.strip("《》") == title[1:-1]:
                val = title if "《" + phrase + "》" not in sub else title[1:-1]
                tr["referents"][-1] = val
                break
        return sub.replace(phrase, val)
    i = sub.lower().index(phrase)
    return sub[:i] + val + sub[i + len(phrase):]


def compose(q, z, lang, tr):
    style = ("用一句话简洁给出最终答案，包含全部关键事实；用完整的句子作答，主语与问题一致。" if lang == "zh" else
             "Output only the final answer in English, as briefly as possible (a name, Yes/No, or a short phrase).")
    if lang == "zh":
        style = '按原问题逐项核对各步结论，合并互补事实。保持对象、属性与取值对应，保留所问时间的精度和完整题名、数值、编号。\n问题指明顺序时依次回答。对可直接摘答的项目不要另作推断。'
        p = ("你是法官模型。下面是把原问题分步检索后得到的各步结论。请只依据这些结论（不得引入外部知识）回答原问题。"
             "如果某步结论给出的是带条件的规定（如按数额、数量、时长分档），先把前面步骤查明的具体数值与各档条件逐一比较，确定适用哪一档；answer 中要写明依据的条款、查明的具体数值和适用结果。"
             "如果结论中没有查明比较所需的数值，answer 写明条款及其各档规定。"
             f"只有这些结论完全不能回答原问题时，answer 才填“{NONE_ANS[lang]}”。{style}\n"
             "只输出JSON：{\"比较\":\"数值与条件的比较过程，无需比较则留空\",\"answer\":\"最终答案\"}\n\n"
             f"原问题：{q}\n分步结论：\n{z}")
        r = parse_json(C(tr, "center", p, model=llm.CENTER_MODEL, max_tokens=500, json_mode=True), {}) or {}
        a = str(r.get("answer") or "").strip()
        return a or NONE_ANS[lang]
    p = ("你是法官模型。下面是把原问题分步检索后得到的各步结论。请只依据这些结论（不得引入外部知识）回答原问题；"
         f"如果这些结论仍不足以回答原问题，只输出“{NONE_ANS[lang]}”。{style}\n\n原问题：{q}\n分步结论：\n{z}\n\n最终答案：")
    return C(tr, "center", p, model=llm.CENTER_MODEL, max_tokens=400).strip()


def split_parallel(q, lang, tr):
    """并行拆分：问题涉及两个以上在问题中点名的不同对象（比较、是否相同等）时，按对象拆成只问单个对象的子问题。
    不涉及多个对象时返回原问题。"""
    if lang == "zh":
        p = ("判断下面的问题是否涉及两个或以上在问题中点名的不同对象（例如比较两个案例、判断两人或两起案件是否相同）。"
             "是则按对象拆分：每个子问题只问其中一个对象回答原问题所需的事实，保留问题中该对象的名称或编号，不要回答问题。"
             "只涉及一个点名对象的问题不拆分，即使它问了多项内容。\n"
             "示例：“案例A与案例B哪一起涉案金额更高？”拆分为[\"案例A的涉案金额是多少？\", \"案例B的涉案金额是多少？\"]。"
             "“案例A的犯罪嫌疑人还涉及哪些其他警情？”只涉及一个点名对象，不拆分。\n"
             "只输出JSON：{\"split\":true或false,\"sub_questions\":[...]}\n问题：" + q)
    else:
        p = ("Decide whether the question is about two or more different entities that are each named in the question "
             "(for example, it compares them or asks whether they share a property). If so, split it into one sub-question per entity, "
             "each asking only for the fact about that one entity that is needed to answer the question. Keep each entity's name exactly as in the question. Do not answer.\n"
             "Examples: \"Who was born first, A or B?\" -> [\"When was A born?\", \"When was B born?\"]; "
             "\"Which film has the director who died later, X or Y?\" -> [\"When did the director of film X die?\", \"When did the director of film Y die?\"]; "
             "\"Are A and B of the same nationality?\" -> [\"What is the nationality of A?\", \"What is the nationality of B?\"]; "
             "\"Where was the director of film X born?\" -> not split (only one entity is named).\n"
             "Output JSON only: {\"split\": true or false, \"sub_questions\": [...]}\nQuestion: " + q)
    r = parse_json(C(tr, "center", p, model=llm.CENTER_MODEL, max_tokens=300, json_mode=True, tag="split"), {}) or {}
    subs = [str(x).strip() for x in (r.get("sub_questions") or []) if str(x).strip()]
    if not (r.get("split") is True or str(r.get("split")).lower() == "true") or not (2 <= len(subs) <= CFG["kmax"][lang]):
        return [q]
    # 规则校验：每个子问题须含有原问题中、而其他子问题没有的内容（即各自对应一个不同的点名对象）
    tk = (lambda x: set(re.findall(r"[A-Za-z0-9\u00C0-\u024F']+", x.lower()))) if lang != "zh" else (lambda x: {x[i:i + 2] for i in range(len(x) - 1)})
    qt = tk(q)
    for i, sq in enumerate(subs):
        others = set().union(*[tk(o) for j, o in enumerate(subs) if j != i])
        if not ((tk(sq) & qt) - others):
            tr["flags"].append("并行拆分未通过规则校验，按原问题处理")
            return [q]
    return subs


def federated(q, nodes, enc, lang, cfg):
    """本文方法。cfg 开关：par（并行拆分）、step（串行分步）、conf（置信度）、idmatch（标识符匹配）、gate（编号门控）、skip_single。"""
    tr = new_trace()
    subs = split_parallel(q, lang, tr) if cfg.get("par", True) else [q]
    if len(subs) == 1:
        return chain(q, nodes, enc, lang, cfg, tr), tr
    tr["parallel"] = subs
    z = []
    for sq in subs:
        a = chain(sq, nodes, enc, lang, cfg, tr)
        if is_none(a):
            tr["flags"].append("并行子问题资料不足，回退原问题")
            return chain(q, nodes, enc, lang, cfg, tr), tr
        z.append((sq, a))
    a = compose(q, "\n".join(f"第{i+1}步：{x}\n结论：{y}" for i, (x, y) in enumerate(z)), lang, tr)
    return a, tr


def chain(q, nodes, enc, lang, cfg, tr):
    """串行分步：存在先后依赖时分步下发，否则一次下发。"""
    steps = plan(q, lang, tr) if cfg.get("step", True) else [q]
    tr.setdefault("plans", []).append(steps)
    if tr.get("plan") is None:
        tr["plan"] = steps
    if len(steps) == 1:
        a, cands = answer_once(q, nodes, enc, lang, cfg, tr)
        tr["steps"].append(dict(q=q, answer=a, cands=cands))
        return a
    z = []
    for k, s in enumerate(steps):
        sq = s if k == 0 else rewrite(s, "\n".join(f"第{i+1}步：{x}\n结论：{y}" for i, (x, y) in enumerate(z)), lang, tr, q0=q, prev=z[-1][1] if z else "")
        a, cands = answer_once(sq, nodes, enc, lang, cfg, tr)
        tr["steps"].append(dict(q=sq, raw=s, answer=a, cands=cands))
        if is_none(a):
            tr["flags"].append(f"第{k+1}步资料不足，回退一次下发")
            a, cands = answer_once(q, nodes, enc, lang, cfg, tr)
            tr["steps"].append(dict(q=q, answer=a, cands=cands, fallback=True))
            return a
        z.append((sq, a))
    return compose(q, "\n".join(f"第{i+1}步：{x}\n结论：{y}" for i, (x, y) in enumerate(z)), lang, tr)


# ---------------------------------------------------------------- 基线
def center_answer(q, ctx_text, lang, tr):
    return C(tr, "center", answer_prompt(q, ctx_text, lang).replace("本节点", "现有"), model=llm.CENTER_MODEL, max_tokens=400).strip()


def fedrag(q, nodes, lang, K, hybrid=False):
    tr = new_trace()
    hq = embed([q])[0]
    pool = []
    for nid, node in nodes.items():
        tr["dispatch"].append((nid, q))
        chunks = node.chunks + node.img_chunks
        CE = np.vstack([node.C, node.IC]) if len(node.img_chunks) else node.C
        vs = CE @ hq
        if hybrid:
            bm, bpool = bm25(node, lang)
            bs = bm.get_scores(toks(q, lang))
            rv = {i: r for r, i in enumerate(np.argsort(-vs)[:K * 2])}
            rb = {i: r for r, i in enumerate(np.argsort(-bs)[:K * 2])}
            sc = {i: 1 / (60 + rv.get(i, 10 ** 6)) + 1 / (60 + rb.get(i, 10 ** 6)) for i in set(rv) | set(rb)}
            sel = sorted(sc, key=lambda i: -sc[i])[:K]
            items = [(sc[i], chunks[i]) for i in sel]
        else:
            items = [(float(vs[i]), chunks[i]) for i in np.argsort(-vs)[:K]]
        tr["upload"].append((nid, "\n".join(f"<{c['title']}>\n{c['text']}" for _, c in items)))
        for s, c in items:
            pool.append((s, nid, c))
    pool.sort(key=lambda x: -x[0])
    keep = pool[:K]
    ctx = "\n".join(f"<{c['title']}>\n{c['text'][:1200]}" for _, _, c in keep)
    a = center_answer(q, ctx, lang, tr)
    tr["center_ctx_chars"] = len(ctx)
    return a, tr


def fedgrag(q, nodes, lang, enc_plain):
    tr = new_trace()
    parts = []
    for nid, node in nodes.items():
        tr["dispatch"].append((nid, q))
        h = enc_plain.encode(node, q, "node")
        sims = node.E @ h
        top = [node.names[i] for i in np.argsort(-sims)[:CFG["n_top"]]]
        facts = [f"{node.nodes[n]['name']}：{node.nodes[n]['desc'][:250]}" for n in top]
        rels, seen = [], set()
        for n in top:
            for m in node.G.neighbors(n):
                key = tuple(sorted((n, m)))
                if key in seen:
                    continue
                seen.add(key)
                rels.append((sims[node.name_idx[n]] + sims[node.name_idx[m]], f"{node.nodes[n]['name']} — {node.nodes[m]['name']}：{node.G.edges[n, m].get('desc','')[:160]}"))
        rels = [r for _, r in sorted(rels, key=lambda x: -x[0])[:CFG["n_rel"]]]
        up = "\n".join(facts + rels)
        tr["upload"].append((nid, up))
        parts.append(f"[节点{nid}]\n{up}")
    ctx = "\n\n".join(parts)
    a = center_answer(q, ctx[:24000], lang, tr)
    return a, tr

# ---------------------------------------------------------------- 对照：通用分解（Self-Ask 式），同样只传答复
SA_ZH = ("你是联合参考咨询的中心馆。你看不到各馆的原始资料，只能向各馆提出问题并收到汇总后的答复。"
         "请根据读者咨询和已有的追问记录，决定下一步：如果还需要向各馆查询，输出一行“追问：<问题>”；如果已能回答，输出一行“最终答案：<答案>”。"
         "最终答案必须依据各馆的答复，不能凭自己的知识作答。每次只输出一行。\n"
         "示例：\n读者咨询：借阅单 J-1024 的借阅人还借过哪些其他文献？\n追问：借阅单 J-1024 的借阅人是谁？\n各馆答复：借阅人是张某。\n"
         "追问：张某还借阅过哪些文献？\n各馆答复：张某还借阅过《A》和《B》。\n最终答案：张某还借阅过《A》和《B》。\n\n")
SA_EN = ("You coordinate a joint reference service. You cannot see the libraries' documents; you can only send questions to the libraries and receive their aggregated answers. "
         "Given the reader's question and the follow-up record so far, decide the next step: if more lookups are needed, output one line \"Follow up: <question>\"; "
         "if you can answer, output one line \"So the final answer is: <answer>\" with only the final answer. The final answer must be based on the libraries' answers, not on your own knowledge. Output one line only.\n"
         "Example:\nQuestion: Who was born first, the director of film A or the director of film B?\nFollow up: Who directed film A?\nIntermediate answer: X.\n"
         "Follow up: Who directed film B?\nIntermediate answer: Y.\nFollow up: When was X born?\nIntermediate answer: 1950.\nFollow up: When was Y born?\nIntermediate answer: 1962.\n"
         "So the final answer is: X\n\n")
def selfask_fed(q, nodes, enc, lang, cfg):
    tr = new_trace(); hist = []
    zh = lang == "zh"
    kmax = CFG["kmax"][lang] + (2 if not zh else 1)
    for it in range(kmax + 1):
        rec = "".join((f"追问：{f}\n各馆答复：{a}\n" if zh else f"Follow up: {f}\nIntermediate answer: {a}\n") for f, a in hist)
        force = it == kmax
        head = SA_ZH if zh else SA_EN
        p = head + (f"读者咨询：{q}\n{rec}" if zh else f"Question: {q}\n{rec}")
        if force:
            p += ("现在必须给出最终答案。\n最终答案：" if zh else "You must now give the final answer.\nSo the final answer is:")
        out = C(tr, "center", p, model=llm.CENTER_MODEL, max_tokens=200, tag="selfask").strip()
        line = out.splitlines()[0].strip() if out else ""
        if force:
            return re.sub(r"^(最终答案[:：]|So the final answer is:)\s*", "", line, flags=re.I) or NONE_ANS[lang], tr
        m_f = re.match(r"^(追问[:：]|Follow up:)\s*(.+)", line, re.I)
        m_a = re.match(r"^(最终答案[:：]|So the final answer is:)\s*(.+)", line, re.I)
        if m_a and hist:
            return m_a.group(2).strip(), tr
        fq = m_f.group(2).strip() if m_f else q          # 未追问就给答案或格式不符时，按原问题下发
        a, cands = answer_once(fq, nodes, enc, lang, cfg, tr)
        tr["steps"].append(dict(q=fq, answer=a, cands=cands))
        hist.append((fq, a))
    return NONE_ANS[lang], tr
