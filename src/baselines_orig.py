"""对比方案，按原始实现与默认设置复现。

FedRAG：Flower 官方联邦 RAG 示例（examples/fedrag）。各客户端按向量检索 k-nn=8 条文档，服务器按检索得分全局排序后做倒数排名融合
（k-rrf=60），取前 k-nn=8 条送入大模型。原示例的提示面向医学选择题，此处只把题干说明换成通用开放问答，版式不变。

RAGRoute：EPFL 开源实现（sacs-epfl/ragroute）。路由器输入为“问题向量＋数据源质心＋数据源独热编码”，经标准化后送入
三层全连接网络（128-64-32，LayerNorm、ReLU、Dropout 0.4），以 0.5 为阈值选择数据源；被选数据源各检索 K=50 条，服务器合并后取前
K_RERANK=15 条送入大模型。原实现的重排使用 bge-reranker-v2-m3，本环境无法运行，采用原代码提供的不重排选项（按检索得分排序）。
路由器训练沿用原脚本的设置：带正类权重的二元交叉熵、Adam（lr=1e-3，weight_decay=1e-5）、梯度裁剪 1.0、CyclicLR（1e-3～5e-3，
step_size_up=10，triangular2）、第115轮后改为 StepLR（step 50，gamma 0.05）、batch 128、150 轮、按验证集准确率保留最优模型。
训练标签按原实现的思路由检索结果产生：某数据源有文档进入“查询全部数据源时合并后的前15条”即记为相关。生成提示用原实现的开放问答提示（FeB4RAG）。
两个方案的生成模型均与本文中心馆模型相同。"""
import json, os, pickle, re
import numpy as np
import llm
from llm import embed
from fk16 import new_trace, C

FR_KNN, FR_RRF = 8, 60
RR_K, RR_KR = 50, 15


def _docs(node):
    chunks = node.chunks + node.img_chunks
    CE = np.vstack([node.C, node.IC]) if len(node.img_chunks) else node.C
    return chunks, CE


def _fmt(c):
    return c["text"][:1200]


# ---------------------------------------------------------------- FedRAG（Flower 示例）
def fedrag_prompt(q, docs, lang):
    ctx = "\n".join(f"Document {i + 1}: {d}" for i, d in enumerate(docs))
    if lang == "zh":
        return (f"你是一名乐于助人的助手，你的任务是依据相关文档回答问题。\n\n以下是相关文档：\n{ctx}\n\n问题：\n{q}\n\n请简洁作答：")
    return (f"You are a helpful assistant, and your task is to answer a question using the relevant documents.\n\n"
            f"Here are the relevant documents:\n{ctx}\n\nQuestion:\n{q}\n\nAnswer concisely: ")


def fedrag_orig(q, nodes, lang):
    tr = new_trace()
    hq = embed([q])[0]
    docs, scores = [], []
    for nid, node in nodes.items():
        tr["dispatch"].append((nid, q))
        chunks, CE = _docs(node)
        vs = CE @ hq
        top = np.argsort(-vs)[:FR_KNN]
        tr["upload"].append((nid, "\n".join(_fmt(chunks[i]) for i in top)))
        for i in top:
            docs.append(_fmt(chunks[i])); scores.append(float(vs[i]))
    order = np.argsort(-np.array(scores))                          # 余弦相似度越大越相关（原示例为 L2 距离越小越相关）
    rrf = {}
    for rank, i in enumerate(order):
        d = docs[i]
        rrf[hash(d)] = (1.0 / (FR_RRF + rank + 1), d)               # 与原实现相同：同一文档以最后一次出现的名次计
    merged = [d for _, d in sorted(rrf.values(), key=lambda x: -x[0])][:FR_KNN]
    a = C(tr, "center", fedrag_prompt(q, merged, lang), model=llm.CENTER_MODEL, max_tokens=400).strip()
    tr["center_ctx_chars"] = sum(len(d) for d in merged)
    return a, tr


# ---------------------------------------------------------------- RAGRoute
FEB_SYS = ("You are a helpful assistant helping to answer user requests based on the provided search result.\n"
           "Your responses should directly address the user's request and must be based on the information obtained from the provided search results.\n"
           "You are forbidden to create new information that is not supported by these results.\n"
           "You must attribute your response to the source from the search results by including citations, for example, [1].")
FEB_SYS_ZH = ("你是一名乐于助人的助手，依据所提供的检索结果回答用户的请求。\n你的回答应直接回应用户的请求，并且必须基于检索结果中获得的信息。\n"
              "禁止编造检索结果不支持的新信息。\n你必须通过引用标明回答所依据的检索结果，例如[1]。")


def ragroute_prompt(q, docs, lang):
    ctx = "\n".join(f"Document [{i}] (Title: {c['title']}) {_fmt(c)}" for i, c in enumerate(docs))
    if lang == "zh":
        return FEB_SYS_ZH, f"以下是检索结果：\n{ctx}\n\n问题如下：\n{q}"
    return FEB_SYS, f"Here are the search results:\n{ctx}\n\nHere is the question:\n{q}"


class MLP:
    """与原实现 CorpusRoutingNN 相同的结构，用 numpy 实现前向、反向与 Adam。"""
    def __init__(self, d, seed=0):
        rng = np.random.default_rng(seed)
        dims = [d, 128, 64, 32]
        self.W, self.b, self.g, self.be = [], [], [], []
        for i in range(3):
            lim = 1 / np.sqrt(dims[i])
            self.W.append(rng.uniform(-lim, lim, (dims[i], dims[i + 1]))); self.b.append(rng.uniform(-lim, lim, dims[i + 1]))
            self.g.append(np.ones(dims[i + 1])); self.be.append(np.zeros(dims[i + 1]))
        lim = 1 / np.sqrt(32)
        self.Wo = rng.uniform(-lim, lim, (32, 1)); self.bo = rng.uniform(-lim, lim, 1)
        self.rng = rng

    def params(self):
        return self.W + self.b + self.g + self.be + [self.Wo, self.bo]

    def forward(self, X, train=False):
        cache, h = [], X
        for i in range(3):
            z = h @ self.W[i] + self.b[i]
            mu = z.mean(1, keepdims=True); var = z.var(1, keepdims=True); zn = (z - mu) / np.sqrt(var + 1e-5)
            y = zn * self.g[i] + self.be[i]; r = np.maximum(y, 0)
            m = (self.rng.random(r.shape) > 0.4) / 0.6 if train else np.ones_like(r)
            cache.append((h, z, mu, var, zn, y, m)); h = r * m
        return (h @ self.Wo + self.bo)[:, 0], (cache, h)

    def backward(self, X, logits, y, pos_w, st):
        cache, h = st
        p = 1 / (1 + np.exp(-logits))
        dlog = ((pos_w * y + (1 - y)) * p - pos_w * y) / len(y)     # BCEWithLogits(pos_weight) 的梯度
        grads = {}
        grads["Wo"] = h.T @ dlog[:, None]; grads["bo"] = dlog.sum(keepdims=True)
        dh = dlog[:, None] @ self.Wo.T
        gW, gb, gg, gbe = [None] * 3, [None] * 3, [None] * 3, [None] * 3
        for i in reversed(range(3)):
            hin, z, mu, var, zn, yv, m = cache[i]
            dr = dh * m; dy = dr * (yv > 0)
            gg[i] = (dy * zn).sum(0); gbe[i] = dy.sum(0)
            dzn = dy * self.g[i]; n = z.shape[1]; inv = 1 / np.sqrt(var + 1e-5)
            dz = inv / n * (n * dzn - dzn.sum(1, keepdims=True) - zn * (dzn * zn).sum(1, keepdims=True))
            gW[i] = hin.T @ dz; gb[i] = dz.sum(0); dh = dz @ self.W[i].T
        return gW + gb + gg + gbe + [grads["Wo"], grads["bo"]]


def _lr_cyclic(it, base=1e-3, mx=5e-3, up=10):
    cyc = it // (2 * up); x = abs(it / up - 2 * cyc - 1)
    return base + (mx - base) * max(0, 1 - x) / (2 ** cyc)


def train_router(X, y, Xv, yv, seed=0):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs, Xvs = (X - mu) / sd, (Xv - mu) / sd
    net = MLP(X.shape[1], seed); P = net.params()
    mA = [np.zeros_like(p) for p in P]; vA = [np.zeros_like(p) for p in P]; t = 0
    pos_w = (len(y) - y.sum()) / max(1, y.sum())
    best, best_P, it, lr_fixed, fixed_it = -1, None, 0, None, 0
    rng = np.random.default_rng(seed)
    for ep in range(1, 151):
        idx = rng.permutation(len(y))
        for s in range(0, len(y), 128):
            bi = idx[s:s + 128]
            logits, st = net.forward(Xs[bi], train=True)
            G = net.backward(Xs[bi], logits, y[bi], pos_w, st)
            norm = np.sqrt(sum((g ** 2).sum() for g in G))
            if norm > 1.0: G = [g / norm for g in G]
            if ep < 115:
                lr = _lr_cyclic(it); it += 1
            else:
                if lr_fixed is None: lr_fixed = lr
                lr = lr_fixed * (0.05 ** (fixed_it // 50)); fixed_it += 1
            t += 1
            for k, (p, g) in enumerate(zip(P, G)):
                g = g + 1e-5 * p                                          # torch Adam 的 weight_decay
                mA[k] = 0.9 * mA[k] + 0.1 * g; vA[k] = 0.999 * vA[k] + 0.001 * g * g
                p -= lr * (mA[k] / (1 - 0.9 ** t)) / (np.sqrt(vA[k] / (1 - 0.999 ** t)) + 1e-8)
        lv, _ = net.forward(Xvs); acc = float(((lv > 0) == (yv > 0.5)).mean())
        if acc > best:
            best, best_P = acc, [p.copy() for p in P]
    for p, bp in zip(P, best_P): p[...] = bp
    return dict(net=net, mu=mu, sd=sd, val_acc=best)


def _features(hq, cents, k):
    n = len(cents)
    return np.concatenate([hq, cents[k], np.eye(n)[k]])


def route_labels(hq, nodes):
    """原实现的标签思路（不重排）：查询全部数据源、合并后的前15条中，有文档来自某数据源即记该数据源相关。"""
    pool = []
    for nid, node in nodes.items():
        _, CE = _docs(node)
        vs = CE @ hq
        for i in np.argsort(-vs)[:RR_K]:
            pool.append((float(vs[i]), nid))
    pool.sort(key=lambda x: -x[0])
    rel = {nid for _, nid in pool[:RR_KR]}
    return [1.0 if nid in rel else 0.0 for nid in nodes]


def build_router(nodes, train_qs, val_qs, path):
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    nids = list(nodes)
    cents = []
    for nid in nids:
        _, CE = _docs(nodes[nid]); c = CE.mean(0); cents.append(c / (np.linalg.norm(c) + 1e-12))
    def mk(qs):
        H = embed(qs); X, Y = [], []
        for hq in H:
            lab = route_labels(hq, nodes)
            for k in range(len(nids)):
                X.append(_features(hq, cents, k)); Y.append(lab[k])
        return np.array(X), np.array(Y)
    X, y = mk(train_qs); Xv, yv = mk(val_qs)
    R = train_router(X, y, Xv, yv)
    R.update(cents=cents, nids=nids, pos_rate=float(y.mean()), n_train=len(train_qs), n_val=len(val_qs))
    pickle.dump(R, open(path, "wb"))
    return R


def ragroute(q, nodes, lang, R):
    tr = new_trace()
    hq = embed([q])[0]
    X = np.array([_features(hq, R["cents"], k) for k in range(len(R["nids"]))])
    logits, _ = R["net"].forward((X - R["mu"]) / R["sd"])
    sel = [nid for nid, l in zip(R["nids"], logits) if l > 0]       # sigmoid > 0.5
    tr["routed"] = sel
    pool = []
    for nid in sel:
        tr["dispatch"].append((nid, q))
        chunks, CE = _docs(nodes[nid])
        vs = CE @ hq
        top = np.argsort(-vs)[:RR_K]
        tr["upload"].append((nid, "\n".join(_fmt(chunks[i]) for i in top)))
        pool += [(float(vs[i]), chunks[i]) for i in top]
    pool.sort(key=lambda x: -x[0])
    keep = [c for _, c in pool[:RR_KR]]
    sysp, user = ragroute_prompt(q, keep, lang)
    llm.METER.role = "center"
    tr["calls"]["center"] += 1
    a = llm.chat(user, model=llm.CENTER_MODEL, system=sysp, max_tokens=500).strip()
    a = re.sub(r"\s*\[\d+\](\[\d+\])*", "", a)                     # 去掉引用标记再评分（只影响格式）
    tr["center_ctx_chars"] = sum(len(_fmt(c)) for c in keep)
    return a, tr


# ---------------------------------------------------------------- 检索量对齐版（稳健性检验）
# 检索资源与本文方法对齐：每个节点以向量与 BM25 两路排序按倒数排名融合（不含本文的标识符加权），
# 按排名取至 AL_NODE 字；中心最多读取 AL_CENTER 字。合并方式、作答提示与原方案相同。
AL_NODE, AL_CENTER = 7000, 35000


def _hybrid_pool(node, q, hq, lang):
    from fk16 import bm25, toks
    chunks, CE = _docs(node)
    vs = (CE @ hq).astype(float)
    bm, pool = bm25(node, lang)
    assert len(pool) == len(chunks)
    bs = np.asarray(bm.get_scores(toks(q, lang)), dtype=float)
    rv = np.argsort(np.argsort(-vs)); rb = np.argsort(np.argsort(-bs))
    sc = 1.0 / (60 + rv) + 1.0 / (60 + rb)
    out, n = [], 0
    for i in np.argsort(-sc):
        t = _fmt(chunks[i])
        if out and n + len(t) > AL_NODE:
            break
        out.append(chunks[i]); n += len(t)
    return out


def _merge_rrf(per_node):
    sc, obj = {}, {}
    for nid, items in per_node:
        for r, c in enumerate(items):
            d = _fmt(c)
            sc[d] = sc.get(d, 0.0) + 1.0 / (FR_RRF + r + 1); obj[d] = c
    out, n = [], 0
    for d, _ in sorted(sc.items(), key=lambda x: -x[1]):
        if out and n + len(d) > AL_CENTER:
            break
        out.append(obj[d]); n += len(d)
    return out


def fedrag_aligned(q, nodes, lang):
    tr = new_trace()
    hq = embed([q])[0]
    per = []
    for nid, node in nodes.items():
        tr["dispatch"].append((nid, q))
        items = _hybrid_pool(node, q, hq, lang)
        tr["upload"].append((nid, "\n".join(_fmt(c) for c in items)))
        per.append((nid, items))
    merged = [_fmt(c) for c in _merge_rrf(per)]
    a = C(tr, "center", fedrag_prompt(q, merged, lang), model=llm.CENTER_MODEL, max_tokens=400).strip()
    tr["center_ctx_chars"] = sum(len(d) for d in merged)
    return a, tr


def ragroute_aligned(q, nodes, lang, R):
    tr = new_trace()
    hq = embed([q])[0]
    X = np.array([_features(hq, R["cents"], k) for k in range(len(R["nids"]))])
    logits, _ = R["net"].forward((X - R["mu"]) / R["sd"])
    sel = [nid for nid, l in zip(R["nids"], logits) if l > 0]
    tr["routed"] = sel
    per = []
    for nid in sel:
        tr["dispatch"].append((nid, q))
        items = _hybrid_pool(nodes[nid], q, hq, lang)
        tr["upload"].append((nid, "\n".join(_fmt(c) for c in items)))
        per.append((nid, items))
    keep = _merge_rrf(per)
    sysp, user = ragroute_prompt(q, keep, lang)
    llm.METER.role = "center"
    tr["calls"]["center"] += 1
    a = llm.chat(user, model=llm.CENTER_MODEL, system=sysp, max_tokens=500).strip()
    a = re.sub(r"\s*\[\d+\](\[\d+\])*", "", a)
    tr["center_ctx_chars"] = sum(len(_fmt(c)) for c in keep)
    return a, tr
