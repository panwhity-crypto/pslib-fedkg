# -*- coding: utf-8 -*-
"""评价指标：BLEU-1/4、ROUGE-L、METEOR（中文按字、英文按词）；RAGAS式 Context Recall、Faithfulness、Fac-F1（LLM评测）。"""
import re
import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
import llm
from llm import chat, parse_json
from fedkg import faithfulness

SM = SmoothingFunction().method1
def toks(s, lang):
    s = (s or "").strip()
    if lang == "zh":
        return [ch for ch in re.sub(r"\s+", "", s) if ch not in "，。；：、（）“”！？,.;:()!?\"'"]
    return re.findall(r"[a-z0-9]+", s.lower())

def lcs(a, b):
    if not a or not b: return 0
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b):
            cur = dp[j + 1]
            dp[j + 1] = prev + 1 if x == y else max(dp[j + 1], dp[j])
            prev = cur
    return dp[-1]

def text_metrics(pred, ref, lang):
    p, r = toks(pred, lang), toks(ref, lang)
    if not p or not r: return dict(bleu1=0.0, bleu4=0.0, rougeL=0.0, meteor=0.0)
    b1 = sentence_bleu([r], p, weights=(1, 0, 0, 0), smoothing_function=SM)
    b4 = sentence_bleu([r], p, weights=(0.25,) * 4, smoothing_function=SM)
    l = lcs(p, r); prec, rec = l / len(p), l / len(r)
    rl = 0.0 if l == 0 else (1 + 1.2 ** 2) * prec * rec / (rec + 1.2 ** 2 * prec)  # ROUGE-L F (beta=1.2)
    m = meteor_score([r], p)
    return dict(bleu1=b1, bleu4=b4, rougeL=rl, meteor=m)

def _norm_claim(x):
    """把评测模型返回的各种形态归一成一句完整陈述。

    修 bug：原实现只保留 isinstance(x, str) 的项，模型若返回
    ["嫌疑车辆", "被盗", "云A12345"] 或 {"subject":..., "predicate":...}
    这类三元组，陈述会被丢掉或只剩第一个字段，导致正确答案也判 0。
    """
    if isinstance(x, str):
        return x.strip()
    if isinstance(x, (list, tuple)):
        parts = [_norm_claim(y) for y in x]
        return "，".join([p for p in parts if p])
    if isinstance(x, dict):
        for key in ("claim", "statement", "text", "fact"):
            if isinstance(x.get(key), str) and x[key].strip():
                return x[key].strip()
        for key in ("subject", "predicate", "object"):
            if key in x:
                parts = [_norm_claim(x.get(k)) for k in ("subject", "predicate", "object")]
                return "，".join([p for p in parts if p])
        vals = [_norm_claim(v) for v in x.values()]
        return "，".join([v for v in vals if v])
    if x is None:
        return ""
    return str(x).strip()


def _decompose(text, model, question=""):
    # 标准答案常省略主语（如“黑色电动自行车，车牌号……”），原提示会把颜色、车型、车牌并成一条陈述，
    # 答案只要少一个属性，整条就判为不支持，召回率为0。现给出问题用于补全主语（分解规则与示例不变）。
    ctx = f"（问题：{question}，可据此补全主语）" if question else ""
    p = ("将下面的文本分解为若干条独立的原子事实陈述（每条只含一个事实，补全指代，保留编号、人名、日期、金额等）。"
         "每条陈述必须是一个完整的句子，不要输出主语、谓语、宾语被拆开的字段；一句话里有几个事实就拆成几条。"
         "示例：文本“张某于3月5日在和平路被抓获，依据第8条处罚款500元。”应分解为"
         "[\"张某于3月5日被抓获。\", \"张某在和平路被抓获。\", \"该处罚依据第8条。\", \"张某被处罚款500元。\"]。"
         "只输出JSON：{\"claims\":[\"...\"]}\n" + ctx + "文本：" + text)
    c = (parse_json(chat(p, model=model, max_tokens=800, json_mode=True), {}) or {}).get("claims") or []
    if isinstance(c, dict):
        c = c.get("claims") or list(c.values())
    claims = [_norm_claim(x) for x in c]
    return [x for x in claims if x][:15]

def _verify(claims, premise, model):
    if not claims: return []
    p = ("对每条陈述判断能否由“前提”推出（语义等价即可，如“约3600元”与“3600元”视为一致）。只输出JSON：{\"verdicts\":[0或1,...]}，顺序与陈述一致。\n"
         f"前提：\n{premise}\n\n陈述：\n" + "\n".join(f"{i+1}. {c}" for i, c in enumerate(claims)))
    v = (parse_json(chat(p, model=model, max_tokens=300, json_mode=True), {}) or {}).get("verdicts") or []
    v = [1 if str(x).strip() in ("1", "1.0", "true", "True") else 0 for x in v]
    return (v + [0] * len(claims))[:len(claims)]

def fac_f1(pred, ref, model, question=""):
    """RAGAS FactualCorrectness(mode=f1)：答案与标准答案双向分解-核验。
    精确率一侧以“问题＋标准答案”为前提：复述问题中已给出的信息（编号、日期、地点）不计为无依据陈述。"""
    if not pred: return 0.0
    pc, rc = _decompose(pred, model, question), _decompose(ref, model, question)
    if not pc or not rc: return 0.0
    prem = (f"问题：{question}\n标准答案：{ref}" if question else ref)
    tp_p = sum(_verify(pc, prem, model)); tp_r = sum(_verify(rc, pred, model))
    P, R = tp_p / len(pc), tp_r / len(rc)
    return 0.0 if P + R == 0 else 2 * P * R / (P + R)

def context_recall(ref, context, model):
    """RAGAS ContextRecall：标准答案分解为陈述，判断每条能否归因于检索上下文。"""
    rc = _decompose(ref, model)
    if not rc or not context: return 0.0
    return sum(_verify(rc, context[:24000], model)) / len(rc)

def evaluate_one(q, ref, pred, context, lang, model=None):
    model = model or llm.EVAL_MODEL
    m = text_metrics(pred, ref, lang)
    m["context_recall"] = context_recall(ref, context, model)
    m["faithfulness"] = faithfulness(pred, context[:24000], model)[0]
    m["fac_f1"] = fac_f1(pred, ref, model)
    return m

KEYS = ["bleu1", "bleu4", "rougeL", "meteor", "context_recall", "faithfulness", "fac_f1"]
NAMES = dict(bleu1="BLEU-1", bleu4="BLEU-4", rougeL="ROUGE-L", meteor="METEOR", context_recall="Context Recall", faithfulness="Faithfulness", fac_f1="Fac-F1")
def mean(ms): return {k: float(np.mean([m[k] for m in ms])) for k in KEYS}
