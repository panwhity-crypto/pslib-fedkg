# -*- coding: utf-8 -*-
"""DashScope(OpenAI兼容)客户端：磁盘缓存 + 并发 + 重试。密钥从环境变量 DASHSCOPE_KEY_FILE 指向的文件读取。"""
import os, json, hashlib, sqlite3, threading, time, re, base64
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_key = open(os.environ["DASHSCOPE_KEY_FILE"]).read().strip() if os.environ.get("DASHSCOPE_KEY_FILE") else os.environ.get("DASHSCOPE_API_KEY", "")
client = OpenAI(api_key=_key, base_url=BASE, timeout=120, max_retries=0)
CACHE = os.environ.get("LLM_CACHE", os.path.join(os.path.dirname(__file__), "cache", "llm.sqlite"))
os.makedirs(os.path.dirname(CACHE), exist_ok=True)
_lock = threading.Lock()
_db = sqlite3.connect(CACHE, check_same_thread=False, timeout=600)   # 多进程并发读写缓存时等待锁
_db.execute("pragma journal_mode=WAL"); _db.execute("pragma synchronous=NORMAL")
_db.execute("create table if not exists c (k text primary key, v text)")
_db.commit()
STATS = {"calls": 0, "cached": 0, "in_tok": 0, "out_tok": 0, "yuan": 0.0}

# 价格表（元 / 1k tokens），取偏高的保守估计，只用于预算熔断，不作为账单
PRICE = {
    "qwen-flash": (0.0003, 0.0012),
    "qwen-plus": (0.0008, 0.0020),
    "qwen-max": (0.0024, 0.0096),
    "qwen3-vl-plus": (0.0015, 0.0045),
    "text-embedding-v4": (0.0005, 0.0),
}
BUDGET_YUAN = float(os.environ.get("BUDGET_YUAN", "3"))


def spent():
    """累计估算花费（元）。缓存命中不计费。"""
    return STATS["yuan"]


def _charge(model, in_tok, out_tok):
    pin, pout = PRICE.get(model, (0.001, 0.004))
    STATS["yuan"] += in_tok / 1000.0 * pin + out_tok / 1000.0 * pout
    STATS["in_tok"] += in_tok
    STATS["out_tok"] += out_tok


def _guard():
    if spent() > BUDGET_YUAN:
        raise RuntimeError(f"BUDGET_EXCEEDED spent={spent():.3f} limit={BUDGET_YUAN}")

def _get(k):
    with _lock:
        r = _db.execute("select v from c where k=?", (k,)).fetchone()
    return r[0] if r else None
def _put(k, v):
    with _lock:
        try:
            _db.execute("insert or replace into c values (?,?)", (k, v)); _db.commit()
        except sqlite3.OperationalError:
            _db.rollback()   # 写缓存失败时回滚，避免未提交的事务占用锁；结果照常返回

NODE_MODEL = os.environ.get("NODE_MODEL", "qwen-flash")     # 节点本地：Qwen3系列轻量模型
CENTER_MODEL = os.environ.get("CENTER_MODEL", "qwen-flash")
SUM_MODEL = os.environ.get("SUM_MODEL", "qwen-flash")
EVAL_MODEL = os.environ.get("EVAL_MODEL", "qwen-flash")
VL_MODEL = os.environ.get("VL_MODEL", "qwen3-vl-plus")
EMB_MODEL = os.environ.get("EMB_MODEL", "text-embedding-v4")

METER = threading.local()   # 计量：每题按角色、按节点累计送入与返回的字数，只记录，不影响调用


_METER_LOCK = threading.Lock()
def _meter(prompt, system, out):
    m = getattr(METER, "chars", None)
    if m is None:
        return
    with _METER_LOCK:
        _meter_add(m, prompt, system, out)


def _meter_add(m, prompt, system, out):
    role = getattr(METER, "role", "other")
    n_in = len(prompt) + len(system or "")
    m[role + "_in"] = m.get(role + "_in", 0) + n_in
    m[role + "_out"] = m.get(role + "_out", 0) + len(out or "")
    nid = getattr(METER, "node", None)
    if role == "node" and nid:
        pn = m.setdefault("per_node", {})
        pn[nid] = pn.get(nid, 0) + n_in + len(out or "")


def chat(prompt, model=None, system=None, temperature=0.0, max_tokens=1500, tag="", json_mode=False):
    out = _chat(prompt, model, system, temperature, max_tokens, tag, json_mode)
    _meter(prompt, system, out)
    return out


CACHE_SCOPE = ""  # Optional per-question namespace for sequential supplemental runs.

def _chat(prompt, model=None, system=None, temperature=0.0, max_tokens=1500, tag="", json_mode=False):
    model = model or NODE_MODEL
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    k = hashlib.sha256(json.dumps([model, msgs, temperature, max_tokens, tag, json_mode] + ([CACHE_SCOPE] if CACHE_SCOPE else []), ensure_ascii=False).encode()).hexdigest()
    v = _get(k)
    if v is not None:
        STATS["cached"] += 1; return v
    kw = {}
    if json_mode: kw["response_format"] = {"type": "json_object"}
    _guard()
    for att in range(8):
        try:
            r = client.chat.completions.create(model=model, messages=msgs, temperature=temperature, max_tokens=max_tokens,
                                               extra_body={"enable_thinking": False}, **kw)
            out = r.choices[0].message.content or ""
            STATS["calls"] += 1
            if r.usage:
                _charge(model, r.usage.prompt_tokens, r.usage.completion_tokens)
            _put(k, out); return out
        except Exception as e:
            msg = str(e)
            if "data_inspection_failed" in msg or "inappropriate" in msg.lower():
                _put(k, ""); return ""
            time.sleep(min(60, 2 ** att + 1))
    return ""

def vl(image_path, prompt, model=None):
    model = model or VL_MODEL
    data = base64.b64encode(open(image_path, "rb").read()).decode()
    k = hashlib.sha256(json.dumps([model, prompt, hashlib.md5(data.encode()).hexdigest()]).encode()).hexdigest()
    v = _get(k)
    if v is not None: return v
    _guard()
    for att in range(8):
        try:
            r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}, {"type": "text", "text": prompt}]}],
                max_tokens=400, temperature=0)
            out = r.choices[0].message.content or ""; _put(k, out)
            STATS["calls"] += 1
            if getattr(r, "usage", None):
                _charge(model, r.usage.prompt_tokens, r.usage.completion_tokens)
            return out
        except Exception as e:
            time.sleep(min(60, 2 ** att + 1))
    return ""

def embed(texts, model=None, dim=1024, batch=10):
    """返回 L2 归一化后的 np.array (n, dim)。"""
    model = model or EMB_MODEL
    out = [None] * len(texts); todo = []
    for i, t in enumerate(texts):
        t = (t or " ")[:8000]
        k = hashlib.sha256(json.dumps([model, dim, t], ensure_ascii=False).encode()).hexdigest()
        v = _get(k)
        if v is not None: out[i] = np.frombuffer(base64.b64decode(v), dtype=np.float32)
        else: todo.append((i, t, k))
    def run(chunk):
        for att in range(8):
            try:
                _guard()
                r = client.embeddings.create(model=model, input=[t for _, t, _ in chunk], dimensions=dim)
                for (i, t, k), d in zip(chunk, r.data):
                    a = np.array(d.embedding, dtype=np.float32); out[i] = a
                    _put(k, base64.b64encode(a.tobytes()).decode())
                u = getattr(r, "usage", None)
                if u is not None:
                    _charge(model, getattr(u, "total_tokens", 0) or (len(chunk) * dim // 4), 0)
                return
            except Exception as e:
                time.sleep(min(60, 2 ** att + 1))
        raise RuntimeError("embedding failed")
    chunks = [todo[j:j + batch] for j in range(0, len(todo), batch)]
    with ThreadPoolExecutor(8) as ex: list(ex.map(run, chunks))
    M = np.stack(out) if out else np.zeros((0, dim), np.float32)
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)

def pmap(fn, items, workers=16):
    with ThreadPoolExecutor(workers) as ex: return list(ex.map(fn, items))

def parse_json(s, default=None):
    if not s: return default
    s = s.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if m: s = m.group(1)
    for a, b in (("{", "}"), ("[", "]")):
        i, j = s.find(a), s.rfind(b)
        if i != -1 and j > i:
            try: return json.loads(s[i:j + 1])
            except Exception: pass
    return default
