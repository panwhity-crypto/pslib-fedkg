"""Same Fac-F1 scorer as src/metrics.py, without other optional metrics."""
import re, numpy as np
import llm
from llm import chat, parse_json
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
