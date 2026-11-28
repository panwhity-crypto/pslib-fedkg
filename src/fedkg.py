# -*- coding: utf-8 -*-
"""论文方法复现：面向分布式节点的联邦知识图谱检索。
节点本地（第4节）：清洗切块 -> 实体关系抽取(JSON, CoT, 动态资料先概括案情) -> 键值索引 -> 视觉实体挂载
                 -> 分层递归摘要(块摘要->文档全局摘要) -> MiA式查询表征 h_mix=δh_q+(1-δ)h_t
                 -> 双通道检索（向量通道Top-N_top+多跳链接；社区通道：种子->h跳局部子图->Leiden->社区摘要）
                 -> 重排 + 结构化提示 -> 候选答案A_k -> 置信度 S_k=α·faithfulness+(1-α)·self
联邦中心（第5节）：路由 -> 加密下发 -> 分组聚合 -> 法官模型 -> 一致性校验/二次投票/回退 -> 缓存
"""
import os, json, re, math, pickle, hashlib, random, requests
from collections import defaultdict, OrderedDict
import numpy as np
import networkx as nx
import igraph as ig
import leidenalg
import llm
from llm import chat, embed, vl, pmap, parse_json

CFG = dict(delta=0.5, n_top=20, K=50, h=3, alpha=0.6, tau=0.45, max_sub=300, n_comm_sum=5, n_comm_keep=3,
           n_chunks=4, n_rel=25, ctx_cap=7000)

# ------------------------------------------------------------------ 建库
def chunk_doc(doc, size, overlap=100):
    t = doc["text"]; out = []; i = 0
    while i < len(t):
        j = min(len(t), i + size)
        if j < len(t):  # 尽量在段落/句号处切
            k = max(t.rfind("\n", i + size // 2, j), t.rfind("。", i + size // 2, j), t.rfind(". ", i + size // 2, j))
            if k > i: j = k + 1
        out.append(t[i:j]);
        if j >= len(t): break
        i = max(j - overlap, i + 1)
    return out

DYN = {"警情通报", "案件卷宗", "研判报告", "news", "警情案例选编", "侦查教学案例"}   # 后两类为改写为馆藏体例后的案例文档
def extract_prompt(title, dtype, text, lang):
    if lang == "zh":
        types = "案件编号、案件类型、人员、地点、时间、机构、物品/证物、车辆、法规条款、作案手法、金额、主题概念"
        term = "公安专业术语与法律概念示例：警情通报、刑事立案、行政拘留、扒窃、入室盗窃、电信网络诈骗、串并案、证物、处罚幅度、数额较大。"
    else:
        types = "person, organization, location, event, product, date, publication/source, concept"
        term = "Keep proper names, dates, numbers and sources exactly as written."
    pre = ("该文本为非结构化叙述。请先用1-3句话概括文本的核心案情/核心事件（写入summary），剔除与案件无关的套话，再抽取实体与关系。"
           if dtype in DYN else "该文本为静态资料。请先用1-2句话概括要点（写入summary），再抽取实体与关系。")
    shot = ('示例输入：“2023年5月1日，东城分局接王某报警称在和平路被盗电动自行车一辆，价值2500元。”\n'
            '示例输出：{"summary":"王某在和平路被盗电动车，价值2500元","entities":[{"name":"王某","type":"人员","description":"报警人，2023年5月1日报称在和平路被盗电动自行车，价值2500元"},'
            '{"name":"和平路","type":"地点","description":"东城区道路，2023年5月1日电动车被盗地点"}],'
            '"relations":[{"source":"王某","target":"和平路","relation":"报案地点","description":"王某报称其电动车在和平路被盗"}]}')
    return (f"你是知识图谱构建助手。{pre}\n实体类型：{types}。{term}\n要求：逐步思考后只输出JSON；实体名称保持原文（编号、日期、金额、车牌等标识符必须原样保留）；"
            f"每个实体的description要综合该实体在本文中的基本信息（含关键数字、时间），每个关系给出description。实体名称和描述使用原文语言。\n{shot}\n\n"
            f"文档标题：{title}\n文本：\n{text}\n\n输出JSON：")

class NodeIndex:
    """单个节点的本地索引。原始数据与图谱只存在于本对象（节点域）内。"""
    def __init__(self, nid, docs, img_root, lang="zh", chunk_size=1200, image_mode="fusion"):
        self.nid, self.docs, self.img_root, self.lang, self.chunk_size = nid, docs, img_root, lang, chunk_size
        self.image_mode = image_mode

    def build(self, workers=24):
        lang = self.lang
        self.chunks = []
        for d in self.docs:
            for k, c in enumerate(chunk_doc(d, self.chunk_size)):
                self.chunks.append(dict(cid=f"{d['doc_id']}#{k}", doc_id=d["doc_id"], title=d["title"], type=d["type"], text=c))
        # 1) 抽取（节点本地轻量模型）
        def ex(c):
            r = chat(extract_prompt(c["title"], c["type"], c["text"], lang), model=llm.NODE_MODEL, max_tokens=3000, json_mode=True)
            return parse_json(r, {}) or {}
        res = pmap(ex, self.chunks, workers)
        ents = defaultdict(lambda: dict(type="", descs=[], chunks=set(), docs=set()))
        rels = defaultdict(lambda: dict(descs=[], w=0, chunks=set()))
        norm = lambda s: re.sub(r"\s+", " ", str(s)).strip().strip("“”\"'《》").lower() if lang == "en" else re.sub(r"\s+", "", str(s)).strip("“”\"'")
        self.disp = {}
        for c, r in zip(self.chunks, res):
            c["summary_ex"] = r.get("summary", "") if isinstance(r, dict) else ""
            for e in (r.get("entities") or []) if isinstance(r, dict) else []:
                if not isinstance(e, dict) or not e.get("name"): continue
                n = norm(e["name"]);
                if not n or len(n) > 60: continue
                self.disp.setdefault(n, str(e["name"]).strip())
                E = ents[n]; E["type"] = E["type"] or e.get("type", "")
                dsc = str(e.get("description", "")).strip()
                if dsc and dsc not in E["descs"]: E["descs"].append(dsc)
                E["chunks"].add(c["cid"]); E["docs"].add(c["doc_id"])
            for rr in (r.get("relations") or []) if isinstance(r, dict) else []:
                if not isinstance(rr, dict): continue
                a, b = norm(rr.get("source", "")), norm(rr.get("target", ""))
                if not a or not b or a == b: continue
                for x, raw in ((a, rr.get("source")), (b, rr.get("target"))):
                    if x not in ents:
                        ents[x]["descs"] = []; self.disp.setdefault(x, str(raw).strip())
                    ents[x]["chunks"].add(c["cid"]); ents[x]["docs"].add(c["doc_id"])
                key = tuple(sorted((a, b)))
                R_ = rels[key]; R_["w"] += 1; R_["chunks"].add(c["cid"])
                dsc = f"{rr.get('relation','')}：{rr.get('description','')}".strip("：")
                if dsc and dsc not in R_["descs"]: R_["descs"].append(dsc)
        # 2) 键值索引：值 = LLM综合描述（多段描述过长时由LLM归并，参照LightRAG）
        def kv(item):
            n, E = item
            ds = E["descs"]
            if not ds: return n, ""
            j = "；".join(ds)
            if len(ds) <= 3 and len(j) < 500: return n, j
            p = (f"请将关于实体“{self.disp.get(n,n)}”的以下多条描述合并为一段完整、无冗余的综合描述，保留所有编号、日期、金额、人名等具体事实，不超过400字：\n" + "\n".join(f"- {x}" for x in ds[:30]))
            return n, chat(p, model=llm.NODE_MODEL, max_tokens=800) or j[:800]
        kvs = dict(pmap(kv, list(ents.items()), workers))
        self.ents = {n: dict(name=self.disp.get(n, n), type=E["type"], desc=kvs[n] or "", chunks=sorted(E["chunks"]), docs=sorted(E["docs"]), kind="text")
                     for n, E in ents.items()}
        self.rels = {k: dict(desc="；".join(R_["descs"])[:600], w=R_["w"], chunks=sorted(R_["chunks"])) for k, R_ in rels.items()}
        # 3) 视觉实体
        self.images = []
        for d in self.docs:
            for im in d.get("images", []):
                self.images.append(dict(doc_id=d["doc_id"], path=os.path.join(self.img_root, im["path"]), caption=im["caption"], title=d["title"]))
        vp = ("请详细描述这张图像中的全部可见信息：逐字转写图中所有文字（编号、车牌、时间、地点、名称等），并描述人物衣着颜色、车辆颜色与类型、物品外观。"
              if lang == "zh" else "Describe all visible information in this image, transcribing all text verbatim.")
        descs = pmap(lambda im: vl(im["path"], vp), self.images, 8)
        for im, ds in zip(self.images, descs):
            n = f"[图像]{im['caption']}"
            im["name"] = n; im["desc"] = f"{im['caption']}（所属文档：{im['title']}）。图像内容：{ds}"
        # 4) 分层递归摘要（MiA-RAG式：块摘要 -> 文档全局摘要）
        sm = llm.SUM_MODEL
        csum = pmap(lambda c: chat(("请用不超过80字概括以下文本块的要点，保留编号、人名、日期、金额：\n" if lang == "zh" else
                                    "Summarize the key points of this passage in <=60 words, keeping names, dates and numbers:\n") + c["text"], model=sm, max_tokens=300), self.chunks, workers)
        for c, s in zip(self.chunks, csum): c["csum"] = s
        bydoc = defaultdict(list)
        for c in self.chunks: bydoc[c["doc_id"]].append(c["csum"])
        def gsum(did):
            ss = bydoc[did]
            if len(ss) == 1: return ss[0]
            return chat(("以下是同一文档按原文顺序排列的各块摘要，请据此生成该文档的全局摘要（不超过200字，保留关键标识符）：\n" if lang == "zh" else
                         "Below are ordered chunk summaries of one document. Write a global summary (<=150 words):\n") + "\n".join(ss), model=sm, max_tokens=500)
        dids = list(bydoc)
        self.doc_sum = dict(zip(dids, pmap(gsum, dids, workers)))
        self.post_build()
        return self

    def post_build(self):
        """依据image_mode组装图（fusion=挂载+建边；separate=图像单独成库；text=去除图像），并计算嵌入。"""
        G = nx.Graph()
        self.nodes = dict(self.ents)
        for n in self.nodes: G.add_node(n)
        for (a, b), R_ in self.rels.items(): G.add_edge(a, b, weight=R_["w"], desc=R_["desc"])
        self.img_nodes = {}
        if self.image_mode in ("fusion", "separate"):
            for im in self.images:
                self.img_nodes[im["name"]] = dict(name=im["name"], type="图像", desc=im["desc"], chunks=[], docs=[im["doc_id"]], kind="image", path=im["path"])
        if self.image_mode == "fusion":
            doc_ents = defaultdict(list)
            for n, E in self.ents.items():
                for d in E["docs"]: doc_ents[d].append(n)
            for n, I in self.img_nodes.items():
                self.nodes[n] = I; G.add_node(n)
                # 与所属文档中的文本实体建立关联边（优先该文档第一块中的实体，至多30个）
                first = f"{I['docs'][0]}#0"
                cand = [e for e in doc_ents[I["docs"][0]] if first in self.ents[e]["chunks"]] or doc_ents[I["docs"][0]]
                for e in cand[:30]: G.add_edge(n, e, weight=1, desc=f"图像证据，属于文档{I['docs'][0]}")
        self.G = G
        self.names = list(self.nodes)
        self.E = embed([f"{self.nodes[n]['name']}：{self.nodes[n]['desc']}"[:1500] for n in self.names])
        self.name_idx = {n: i for i, n in enumerate(self.names)}
        self.C = embed([f"{c['title']}\n{c['text']}" for c in self.chunks])
        self.chunk_by_id = {c["cid"]: c for c in self.chunks}
        self.dids = list(self.doc_sum)
        self.DS = embed([self.doc_sum[d] for d in self.dids])
        if self.image_mode == "separate":
            self.inames = list(self.img_nodes); self.IE = embed([self.img_nodes[n]["desc"][:1500] for n in self.inames]) if self.inames else None
        return self

    def with_image_mode(self, mode):
        import copy
        o = copy.copy(self); o.image_mode = mode; return o.post_build()

# ------------------------------------------------------------------ 查询表征（式3、式4）
class QueryEncoder:
    """mode='mia': h_mix=δh_q+(1-δ)h_t，h_t 为查询+全局摘要拼接后的表征（可选线性适配器，InfoNCE微调）；mode='plain'：仅 h_q。"""
    def __init__(self, mode="mia", delta=0.5, adapter=None):
        self.mode, self.delta, self.adapter = mode, delta, adapter
    def encode(self, node, q, task="node", extra=""):
        inst = "任务：检索与查询相关的实体节点" if task == "node" else "任务：检索与查询相关的文本块"
        hq = embed([f"{q} {extra}".strip()])[0]
        if self.mode == "plain": return hq
        # 全局背景 S：与查询最相关的文档全局摘要（节点内多文档时取Top-2拼接）
        sims = node.DS @ hq; top = np.argsort(-sims)[:2]
        S = "\n".join(node.doc_sum[node.dids[i]] for i in top)
        ht = embed([f"{inst}\n查询：{q} {extra}\n[查询结束]\n全局摘要：{S}\n[{ 'd_n' if task=='node' else 'd_c'}]"])[0]
        h = self.delta * hq + (1 - self.delta) * ht
        if self.adapter is not None: h = self.adapter(h, task)
        return h / (np.linalg.norm(h) + 1e-9)

# ------------------------------------------------------------------ 节点本地检索与推理
_rerank_cache = {}
def rerank(q, docs, top):
    if not docs: return []
    k = hashlib.md5((q + "||".join(docs)).encode()).hexdigest()
    if k in _rerank_cache: sc = _rerank_cache[k]
    else:
        sc = None
        for _ in range(4):
            try:
                r = requests.post("https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
                                  headers={"Authorization": "Bearer " + llm._key},
                                  json={"model": "gte-rerank-v2", "input": {"query": q, "documents": docs}, "parameters": {"return_documents": False}}, timeout=60)
                res = r.json()["output"]["results"]; sc = [0] * len(docs)
                for x in res: sc[x["index"]] = x["relevance_score"]
                break
            except Exception: pass
        if sc is None: sc = [1.0] * len(docs)
        _rerank_cache[k] = sc
    order = np.argsort(-np.array(sc))[:top]
    return [(docs[i], sc[i]) for i in order]

def parse_keywords(q, lang):
    p = ("请将下面的查询解析为两类关键词：entity_keywords（指向具体事实的实体词，如编号、人名、地名、物品）与concept_keywords"
         "（概括查询目标及其上位概念的概念词）。只输出JSON：{\"entity_keywords\":[...],\"concept_keywords\":[...]}\n查询：" + q)
    r = parse_json(chat(p, model=llm.NODE_MODEL, max_tokens=300, json_mode=True), {}) or {}
    ek = [str(x) for x in r.get("entity_keywords", [])][:10]; ck = [str(x) for x in r.get("concept_keywords", [])][:10]
    return ek or [q], ck or [q]

def community_summary(node, members):
    ents = sorted(members)[:40]
    lines = [f"- {node.nodes[n]['name']}：{node.nodes[n]['desc'][:300]}" for n in ents]
    sub = node.G.subgraph(members)
    rl = [f"- {node.nodes[a]['name']} — {node.nodes[b]['name']}：{d.get('desc','')[:200]}" for a, b, d in list(sub.edges(data=True))[:40]]
    p = ("以下是知识图谱中一个社区的实体与关系描述。请汇总生成社区摘要（不超过350字），保留编号、人名、日期、金额、车牌、条款号等具体事实，并说明实体之间的关联。\n"
         "实体：\n" + "\n".join(lines) + "\n关系：\n" + "\n".join(rl) + "\n社区摘要：")
    return chat(p, model=llm.NODE_MODEL, max_tokens=700)

class LRU(OrderedDict):
    def __init__(self, cap=2000): super().__init__(); self.cap = cap
    def get2(self, k):
        if k in self: self.move_to_end(k); return self[k]
    def put(self, k, v):
        self[k] = v; self.move_to_end(k)
        if len(self) > self.cap: self.popitem(last=False)
COMM_LRU = LRU()

def retrieve(node, q, enc, channels=("vec", "comm"), lang="zh"):
    """返回结构化上下文dict（实体、关系、文本块、社区摘要、图像）。"""
    ek, ck = parse_keywords(q, lang)
    ctx = dict(entities=[], relations=[], chunks=[], communities=[], images=[])
    if "vec" in channels:
        h = enc.encode(node, q, "node", " ".join(ek))
        sims = node.E @ h
        top = [node.names[i] for i in np.argsort(-sims)[:CFG["n_top"]]]
        # 多跳实体链接：1跳邻居关系 + 链接到的图像实体
        rels, seen = [], set()
        for n in top:
            for m in node.G.neighbors(n):
                key = tuple(sorted((n, m)))
                if key in seen: continue
                seen.add(key)
                d = node.G.edges[n, m].get("desc", "")
                score = sims[node.name_idx[n]] + sims[node.name_idx[m]]
                rels.append((score, n, m, d))
                if node.nodes[m]["kind"] == "image" and m not in top: ctx["images"].append(m)
        rels.sort(key=lambda x: -x[0])
        ctx["entities"] = top
        ctx["relations"] = [(node.nodes[a]["name"], node.nodes[b]["name"], d) for _, a, b, d in rels[:CFG["n_rel"]]]
        # 事实细节：实体来源文本块，按出现频次+相似度排序
        hc = enc.encode(node, q, "chunk", " ".join(ek))
        cnt = defaultdict(float)
        for r_, n in enumerate(top):
            for cid in node.nodes[n]["chunks"]: cnt[cid] += 1.0 / (1 + r_)
        cs = sorted(cnt, key=lambda cid: -(cnt[cid] + 2 * float(node.C[node.chunks.index(node.chunk_by_id[cid])] @ hc)))
        ctx["chunks"] = cs[:CFG["n_chunks"]]
        for n in top:
            if node.nodes[n]["kind"] == "image" and n not in ctx["images"]: ctx["images"].append(n)
    if node.image_mode == "separate" and node.inames:
        h = enc.encode(node, q, "node", " ".join(ek))
        s = node.IE @ h
        ctx["images"] += [node.inames[i] for i in np.argsort(-s)[:3]]
    if "comm" in channels:
        eq = enc.encode(node, " ".join(ck), "node") if enc.mode == "plain" else enc.encode(node, q, "node", " ".join(ck))
        sims = node.E @ eq
        order = np.argsort(-sims)
        seeds = [node.names[i] for i in order[:CFG["K"]] if sims[i] > CFG["tau"]]
        if not seeds: seeds = [node.names[i] for i in order[:5]]
        # h跳扩展（受子图规模上限约束，按相似度优先保留）
        local = set(seeds); frontier = set(seeds)
        for _ in range(CFG["h"]):
            nxt = set()
            for n in frontier: nxt.update(node.G.neighbors(n))
            nxt -= local
            if len(local) + len(nxt) > CFG["max_sub"]:
                nxt = set(sorted(nxt, key=lambda n: -sims[node.name_idx[n]])[:CFG["max_sub"] - len(local)])
            local |= nxt; frontier = nxt
            if not frontier: break
        sub = node.G.subgraph(local)
        gi = ig.Graph.from_networkx(sub)
        names = gi.vs["_nx_name"]
        part = leidenalg.find_partition(gi, leidenalg.ModularityVertexPartition, weights=[e["weight"] for e in gi.es] if gi.ecount() else None, seed=0)
        comms = [set(names[v] for v in c) for c in part if len(c) >= 2] or [set(seeds)]
        sset = set(seeds)
        comms.sort(key=lambda c: -(len(c & sset) + np.mean([sims[node.name_idx[n]] for n in c])))
        sums = []
        for c in comms[:CFG["n_comm_sum"]]:
            key = (node.nid, node.image_mode, frozenset(c))
            s = COMM_LRU.get2(key)
            if s is None: s = community_summary(node, c); COMM_LRU.put(key, s)
            sums.append(s)
        ctx["communities"] = [s for s, _ in rerank(q, [s for s in sums if s], CFG["n_comm_keep"])]
        ctx["subgraph_size"] = len(local); ctx["n_comms"] = len(comms)
    ctx["images"] = list(dict.fromkeys(ctx["images"]))[:4]
    return ctx

def render_ctx(node, ctx, cap=None):
    cap = cap or CFG["ctx_cap"]
    parts = []
    if ctx["entities"]:
        parts.append("【实体】\n" + "\n".join(f"- {node.nodes[n]['name']}：{node.nodes[n]['desc'][:250]}" for n in ctx["entities"] if node.nodes[n]['kind'] == 'text'))
    if ctx["relations"]:
        parts.append("【关系】\n" + "\n".join(f"- {a} — {b}：{d[:160]}" for a, b, d in ctx["relations"]))
    if ctx["images"]:
        parts.append("【图像证据】\n" + "\n".join(f"- {node.nodes.get(n, node.img_nodes.get(n))['desc'][:500]}" for n in ctx["images"]))
    if ctx["communities"]:
        parts.append("【社区摘要】\n" + "\n".join(f"- {s}" for s in ctx["communities"]))
    if ctx["chunks"]:
        parts.append("【原文片段】\n" + "\n".join(f"<{node.chunk_by_id[c]['title']}>\n{node.chunk_by_id[c]['text'][:900]}" for c in ctx["chunks"]))
    s = "\n\n".join(parts)
    return s[:cap]

INSUFF = "本节点资料不足以回答"
def answer_prompt(q, ctx_text, lang):
    style = ("用一句话简洁回答，包含问题要求的全部关键事实（编号、人名、日期、金额、条款等），不要解释推理过程。"
             if lang == "zh" else "Give only the final answer as briefly as possible (a name, yes/no, or a short phrase), with no explanation.")
    return (f"请仅依据下列检索到的资料回答问题。{style}若资料中没有足够信息，直接回答“{INSUFF}”。\n\n{ctx_text}\n\n问题：{q}\n回答：")

def faithfulness(answer, context, model, lang="zh"):
    """RAGAS faithfulness：将答案分解为陈述，逐条判断能否由上下文推出。"""
    if not answer or INSUFF in answer or not context: return 0.0, []
    p1 = ("将下面的回答分解为若干条独立、完整的原子陈述（每条可单独判断真假，补全指代）。只输出JSON：{\"statements\":[...]}\n"
          f"问题相关回答：{answer}")
    st = (parse_json(chat(p1, model=model, max_tokens=800, json_mode=True), {}) or {}).get("statements") or []
    st = [s for s in st if isinstance(s, str)][:12]
    if not st: return 0.0, []
    p2 = ("请判断每条陈述能否由给定上下文直接推出。对每条输出verdict（1=能推出，0=不能）。只输出JSON：{\"results\":[{\"statement\":...,\"verdict\":0或1}]}\n"
          f"上下文：\n{context}\n\n陈述：\n" + "\n".join(f"{i+1}. {s}" for i, s in enumerate(st)))
    rs = (parse_json(chat(p2, model=model, max_tokens=1200, json_mode=True), {}) or {}).get("results") or []
    v = [1 if str(r.get("verdict", 0)).strip() in ("1", "1.0", "True", "true") else 0 for r in rs if isinstance(r, dict)]
    return (sum(v) / len(st) if v else 0.0), st

def self_consistency(q, answer, model):
    if not answer or INSUFF in answer: return 0.0
    p = ("请评估回答与问题的相关程度及是否完整回应了问题，给出0到1之间的分数（1=完全切题且完整，0=无关或未回答）。只输出JSON：{\"score\":数值}\n"
         f"问题：{q}\n回答：{answer}")
    r = parse_json(chat(p, model=model, max_tokens=100, json_mode=True), {}) or {}
    try: return float(min(1, max(0, float(r.get("score", 0)))))
    except Exception: return 0.0

def node_answer(node, q, enc, channels=("vec", "comm"), lang="zh", gen_model=None, conf=True):
    ctx = retrieve(node, q, enc, channels, lang)
    ct = render_ctx(node, ctx)
    a = chat(answer_prompt(q, ct, lang), model=gen_model or llm.NODE_MODEL, max_tokens=400).strip()
    out = dict(node=node.nid, answer=a, context=ct, ctx_meta={k: v for k, v in ctx.items() if k in ("subgraph_size", "n_comms")})
    if conf:
        f, _ = faithfulness(a, ct, llm.NODE_MODEL)
        s = self_consistency(q, a, llm.NODE_MODEL)
        out.update(phi_ground=f, phi_self=s, conf=CFG["alpha"] * f + (1 - CFG["alpha"]) * s)
    return out

# ------------------------------------------------------------------ 联邦中心
try:
    from gmssl.sm4 import CryptSM4, SM4_ENCRYPT, SM4_DECRYPT
    _SM4KEY = os.urandom(16)
    def sm4_enc(s):
        c = CryptSM4(); c.set_key(_SM4KEY, SM4_ENCRYPT); return c.crypt_ecb(s.encode())
    def sm4_dec(b):
        c = CryptSM4(); c.set_key(_SM4KEY, SM4_DECRYPT); return c.crypt_ecb(b).decode()
except Exception:
    sm4_enc = lambda s: s.encode(); sm4_dec = lambda b: b.decode()

def route(q, nodes):
    """密级判定与业务分类：实验中全部节点均有权限（与论文实验设置一致），返回全部活跃节点。"""
    return list(nodes)

def judge_prompt(q, cands, lang):
    lines = "\n".join(f"[候选{i+1}｜节点{c['node']}｜置信度{c['conf']:.2f}] {c['answer']}" for i, c in enumerate(cands))
    style = ("用一句话简洁给出最终答案，包含全部关键事实。" if lang == "zh" else "Output only the final answer as briefly as possible (a name, yes/no, or a short phrase).")
    return ("你是法官模型。下面是各节点基于本地资料给出的候选答案及置信度。请只依据这些候选答案（不得引入外部知识）完成去噪与归纳："
            "优先采信高置信度答案；忽略“资料不足”类答案和与高置信度答案矛盾的低置信度内容；当不同节点提供了问题不同部分的事实时，将它们合并为完整答案。"
            f"{style}\n\n问题：{q}\n候选答案：\n{lines}\n\n最终答案：")

def consistent(q, ans, cands, model):
    inf = [c for c in cands if INSUFF not in c["answer"] and c["conf"] >= 0.3]
    if not inf: return True
    p = ("判断“最终答案”中的关键事实是否与“候选答案”的多数（按置信度加权）一致，且未出现候选答案中都没有的新事实。只输出JSON：{\"consistent\":true或false}\n"
         f"问题：{q}\n最终答案：{ans}\n候选答案：\n" + "\n".join(f"- (置信度{c['conf']:.2f}) {c['answer']}" for c in inf))
    r = parse_json(chat(p, model=model, max_tokens=50, json_mode=True), {}) or {}
    return bool(r.get("consistent", True))

def judge(q, cands, lang, model=None, check=True):
    model = model or llm.CENTER_MODEL
    cands = sorted(cands, key=lambda c: -c["conf"])
    a = chat(judge_prompt(q, cands, lang), model=model, max_tokens=500).strip()
    info = dict(second_vote=False, fallback=False)
    if check and not consistent(q, a, cands, model):
        info["second_vote"] = True
        votes = [chat(judge_prompt(q, cands, lang), model=model, max_tokens=500, temperature=0.7, tag=f"v{i}").strip() for i in range(3)]
        ok = [v for v in votes if consistent(q, v, cands, model)]
        if ok: a = ok[0]
        else:
            info["fallback"] = True
            a = "；".join(c["answer"] for c in cands if INSUFF not in c["answer"]) or a
    return a, info

GROUPS = {"sd": [["N1", "N2"], ["N3", "N4", "N5"]], "mh": [["N1", "N2"], ["N3", "N4", "N5"]]}
ANSWER_CACHE = LRU(5000)

def federated_query(q, nodes, enc, lang="zh", channels=("vec", "comm"), groups=None, hier=True):
    """算法1。nodes: {nid: NodeIndex}。返回最终答案及各节点候选。"""
    ck = (q, id(enc), tuple(channels), tuple(sorted(nodes)), nodes[list(nodes)[0]].image_mode)
    hit = ANSWER_CACHE.get2(ck)
    if hit: return hit
    KQ = route(q, nodes)
    msg = sm4_enc(q)  # 加密下发
    cands = pmap(lambda k: node_answer(nodes[k], sm4_dec(msg), enc, channels, lang), KQ, 5)
    if hier and groups:
        gres = []
        for g in groups:
            cs = [c for c in cands if c["node"] in g]
            if not cs: continue
            if len(cs) == 1: gres.append(dict(node="+".join(g), answer=cs[0]["answer"], conf=cs[0]["conf"])); continue
            ga, _ = judge(q, cs, lang, check=False)
            gres.append(dict(node="+".join(g), answer=ga, conf=max(c["conf"] for c in cs)))
        final, info = judge(q, gres, lang)
    else:
        final, info = judge(q, cands, lang)
    out = dict(answer=final, cands=cands, info=info, context="\n\n".join(f"<节点{c['node']}>\n{c['context']}" for c in cands))
    ANSWER_CACHE.put(ck, out)
    return out
