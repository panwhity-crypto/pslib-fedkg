
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from llm import chat, parse_json, pmap
topics=["接处警与现场处置","社区警务与群防群治","治安防控与巡逻勤务","刑侦工作与视频侦查","法制审核与执法规范","警务保障与队伍建设","反诈宣传与群众工作","交通管理与道路安全","重点场所与行业管理","公安史志与年度工作回顾","公安理论研究与对策分析","涉案财物与证据管理"]
def g(t):
    p=f"请写40句彼此不同的中文句子，风格为中国地方公安机关的公文、警情通报、工作志或研究文献，主题：{t}。要求：每句30-70字；不出现任何具体人名、案件编号、车牌号、具体金额和具体日期；不含真实地名，如需地名用“本市”“辖区”。以JSON数组输出，只输出数组。"
    return parse_json(chat(p,model="qwen-plus",temperature=0.9,max_tokens=4000,tag=t),[])
res=pmap(g,topics,12); bank={t:r for t,r in zip(topics,res)}
print({t:len(v) for t,v in bank.items()}); json.dump(bank,open("data/filler_bank.json","w"),ensure_ascii=False,indent=1)