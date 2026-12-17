"""Chinese U2. Inputs are reader query, method switches and local indexes only.

Unmodified retrieval, English prompts and query-block composition are loaded from
the published R1.1 module. Do not import any dataset generator, evaluation or labels.
"""
import importlib.util
from pathlib import Path
import re
import llm
from llm import parse_json

CODES=re.compile(r'(?<![a-zA-Z0-9])[A-Z]{1,8}(?:-\d+){2,}(?!\d)')
TITLE=re.compile('《[^《》\\n]{2,60}》')
NAME=re.compile(r'[\u3400-\u9fff]某[\u3400-\u9fff]')
MISS=re.compile(r'无相关|暂无|未能|未(?:提及|记载|知|说明|提供|明确|载明|找到|查明|标明|查到)|不详|未知|无法确定|不适用|缺失|^(?:无|-|NULL|N/A)$',re.I)
PERSON_ROLES={'报警人':r'报警人|报案人|报案者|报警者|来电人',
              '嫌疑人':r'嫌疑人|嫌犯|作案人|涉案人',
              '民警':r'承办|民警|警员|跟进人|经办人'}
def role(field):
    return next((key for key,pat in PERSON_ROLES.items() if re.search(pat,field)),None)

def check_entity(field,val,source):
    """Reject contradicted personal roles. Never supply any answer or choose a library."""
    expected=role(field)
    for token in NAME.findall(val):
        if token not in source:return False
        patterns={
           '报警人': rf'(?:报案人|报警人|报案者|报警者|来电人)(?:是|为|叫|名为|[:：])?{token}|(?:接到|接)(?:群众)?{token}(?:的)?(?:报警|报案)|{token}(?:向[^。；]{{1,12}})?(?:报案|报警)|{token}于[^。；]{{1,38}}(?:报警|报案)',
           '嫌疑人':rf'(?:嫌疑人|嫌犯|作案人|涉案人)(?:名为|是|为|叫|[:：])?{token}',
           '民警':rf'(?:民警|承办人|警员|经办人)(?:是|为|[:：])?{token}|{token}(?:负责)?跟进'}
        found={k for k,p in patterns.items()if re.search(p,source)}
        if expected and found and expected not in found:return False
    for token in CODES.findall(val)+re.findall(r'(?<![A-Za-z-])[A-Z]{1,8}-\d{3,}(?!\d)',val):
        if token not in source:return False
    for token in TITLE.findall(val):
        if token.strip('《》') not in source:return False
    return True

def focus(lib,node,q,ctx):
    """Limit noisy evidence after retrieval, within the existing hit list only."""
    targets=lib.detect_ids(q,'zh')
    if not targets or (re.search(r'其他|其余|另涉|还涉及|哪些其他',q) and not TITLE.search(q)):return ctx
    wanted=[k for k in ctx['chunks'] if any(t in node.chunk_by_id[k]['title']+node.chunk_by_id[k]['text'] for t in targets)]
    if not wanted:return ctx
    doc_ids={node.chunk_by_id[k]['doc_id']for k in wanted}
    images=[x for x in ctx['images'] if doc_ids.intersection(node.nodes[x]['docs'])]
    exact=[x for x in ctx['entities']if doc_ids.intersection(node.nodes[x]['docs'])]
    rels=[(a,b,d) for a,b,d in ctx['relations']if any(t.strip('《》') in a+b for t in targets)]
    return dict(entities=exact,relations=rels,chunks=wanted,images=images)

def text_source(ct):
    body=re.split(r'【(?:图像证据|原文片段)】',ct,1)
    return body[-1]

def build(central=False):
    path=Path(__file__).resolve().parents[1]/'supplement'/'fk16_r11.py'
    spec=importlib.util.spec_from_file_location('u2_central' if central else 'u2_federated',path)
    lib=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    if central:
        for k in ('n_top','n_rel','n_chunks','ctx_cap'):lib.CFG[k]*=5
    old={k:getattr(lib,k) for k in ('plan','rewrite','split_parallel','retrieve','answer_prompt','compose','aggregate','read_fields','federated','node_answer')}
    def retrieve(node,q,enc,lang,use_idmatch=True):
        ctx=old['retrieve'](node,q,enc,lang,use_idmatch)
        return focus(lib,node,q,ctx) if lang=='zh' else ctx
    def split(q,lang,tr):
        if lang!='zh':return old['split_parallel'](q,lang,tr)
        ids=list(dict.fromkeys(CODES.findall(q)))
        if len(ids)<=1:return old['split_parallel'](q,lang,tr)
        # Only independent object lookups can be parallelised. A comparison still requires composition.
        subs=old['split_parallel'](q,lang,tr)
        if len(subs)==len(ids) and all(sum(t in sub for t in ids)==1 for sub in subs) and all(sum(t in s for s in subs)==1 for t in ids):
            return sorted(subs,key=lambda s:next(i for i,t in enumerate(ids)if t in s))
        return [q]
    def plan(q,lang,tr):
        if lang!='zh':return old['plan'](q,lang,tr)
        # Explicit links to a second document are different from facts about an object named in the query.
        if not TITLE.search(q) and re.search(r'引用|所引|参考文献|据以|依据|细则|文件全称|著作|引文|书名|题名',q):
            p=('你负责联合参考咨询中的检索规划。问题中提到一份材料引用或依据另一份未给出名称的资料时，如果还要查该资料本身规定的内容，'
               '必须先查出所引资料的完整题名。不能因为已知第一份材料的编号而把两次独立检索混作一次。'
               '请输出 JSON。字段 linked 是布尔值，表示是否需要先查题名再到另一份资料中继续查。'
               '如需要，first 为第一步的完整查询，保留所有原编号、第一份资料可查的全部所问属性，并问及被引用资料的完整题名（保留书名号），'
               'second 为仅询问第二份资料所规定内容的查询，用“上一步的结果”指代该资料，不重复原编号或第一步问题。不要给出答案。'
               '\n问题：'+q)
            rec=parse_json(lib.C(tr,'center',p,model=llm.CENTER_MODEL,max_tokens=320,json_mode=True,tag='source-dependency'),{}) or {}
            if isinstance(rec,dict):
                a=str(rec.get('first','')).strip();b=str(rec.get('second','')).strip()
                if str(rec.get('linked')).lower()=='true' and a and b and all(t in a and t not in b for t in CODES.findall(q)) and any(x in b for x in lib.REF['zh']):
                    tr.setdefault('reference_plans',[]).append([a,b])
                    return [a,b]
        return old['plan'](q,lang,tr)
    def rewrite(sub,z,lang,tr,q0='',prev=''):
        if lang=='zh':
            titles=list(dict.fromkeys(t for t in TITLE.findall(prev) if t not in q0))
            ref=next((x for x in lib.REF['zh'] if x in sub),None)
            if ref and len(titles)==1:
                tr.setdefault('referents',[]).append(titles[0])
                return sub.replace('《'+ref+'》',ref).replace(ref,titles[0])
        return old['rewrite'](sub,z,lang,tr,q0,prev)
    def answer_prompt(q,ct,lang):
        if lang!='zh':return old['answer_prompt'](q,ct,lang)
        return ('提取本馆能够直接证实的答复。资料可能分散在不同的馆。先逐项识别每一个所问属性，独立处理。即使只找到其中一项，也必须返回该项。'
            '按原文片段和附图核对，实体关系仅作线索。值要与题中对象、角色相符。一个人出现不代表其具有题中身份，不能把报案人当成嫌疑人，也不能据此推断其他角色。'
            '只列有依据的项目。姓名、完整书名号、日期时分、编号和单位按原文保留。多对象或名单中各项须在字段名中写明对应对象编号，逐案绑定。'
            '问及其他案例时不要只列首案。问及适用规定时保留条号、数额界限和相应处理方式。'
            '只输出JSON对象，facts为数组，每项两个字符串field（所问属性名）和value（具体取值），complete为能否答全的布尔值。无事实时返回空数组，勿解释缺失原因。'
            '\n\n馆藏材料：\n'+ct+'\n\n问题：'+q+'\n只输出 JSON：')
    def read_fields(prompt,tr,role,model,lang):
        if lang!='zh':return old['read_fields'](prompt,tr,role,model,lang)
        data=prompt.rsplit('\n\n问题：',1)
        ct=data[0].split('\n\n馆藏材料：\n',1)[-1]
        src=text_source(ct)
        raw=lib.C(tr,role,prompt,model=model,max_tokens=720,json_mode=True)
        rec=parse_json(raw,{})
        if not isinstance(rec,dict) or not isinstance(rec.get('facts'),list):
            tr['flags'].append('invalid_fact_schema')
            return lib.INSUFF
        items=[]
        for row in rec['facts']:
            if not isinstance(row,dict):continue
            k=str(row.get('field') or '').strip()
            val=str(row.get('value') or '').strip().rstrip('。')
            if not k or not val or lib.is_none(val) or MISS.search(val):continue
            if not check_entity(k,val,src) or any(obj not in src for obj in CODES.findall(k)):
                tr['flags'].append('unsupported_value_or_role')
                continue
            items.append(k+'为'+val)
        if not items:return lib.INSUFF
        return ('' if str(rec.get('complete')).lower()=='true' else '部分：')+'；'.join(dict.fromkeys(items))+'。'
    def aggregate(q,ups,lang,cfg,tr):
        if lang!='zh':return old['aggregate'](q,ups,lang,cfg,tr)
        valid=[u for u in ups if not lib.is_none(u['answer']) and u['conf']>=lib.CFG['tau']]
        if len(valid)==1 and cfg.get('skip_single',True):
            tr['judge_skipped']+=1
            return valid[0]['answer']
        if not valid:return lib.NONE_ANS[lang]
        return old['aggregate'](q,ups,lang,cfg,tr)
    def compose(q,z,lang,tr):
        if lang=='zh':
            ids=list(dict.fromkeys(CODES.findall(q)))
            if len(ids)>1 and not re.search(r'比较|更早|更晚|相同|一样|哪[个起案]|是否|差距|共同|合计|差额|相差|分别高',q):
                pairs=re.findall(r'第\d+步：(.*?)\n结论：(.*?)(?=\n第\d+步：|\Z)',z,re.S)
                slots=[]
                for key in ids:
                    match=[a for sq,a in pairs if key in sq and not any(k in sq for k in ids if k!=key)]
                    if len(match)!=1:break
                    body=re.sub('^部分[：:]','',match[0].strip()).rstrip('。')
                    if any(k in body for k in ids if k!=key):break
                    slots.append(body if key in body else key+'的'+body)
                if len(slots)==len(ids):return '；'.join(slots)+'。'
        return old['compose'](q,z,lang,tr)
    lib.retrieve=retrieve
    lib.plan=plan
    lib.split_parallel=split
    lib.rewrite=rewrite
    lib.answer_prompt=answer_prompt
    lib.read_fields=read_fields
    lib.aggregate=aggregate
    lib.compose=compose
    return lib
