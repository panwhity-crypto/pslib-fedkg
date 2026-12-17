"""Reconstruct the eight suggested manuscript tables from the portable release.
Uses only Python's standard library. Run with assertions enabled.
"""
from paths320 import *
from collections import Counter, defaultdict
from design320 import K
from review320 import NAMES
from portable320 import verify, close, RELEASE
import statistics,sys
from decimal import Decimal, ROUND_HALF_UP

DEST=PUBLIC/'work'/'study320-verify'
LABEL=dict(zip(K,K[:5]+['跨馆信息互补','跨馆依赖查询','多对象协同查询']))
EN={'compositional':'组合类','comparison':'比较类','inference':'推理类','bridge_comparison':'桥接比较类','all':'总体'}
MAIN=['fedrag','fedrag_al','ragroute','ragroute_al','single','ours','central']
FACT=['ans1','ev1','ours','ev']
ABL=['ours','nostep','nopar','noid','noconf','noverify']
CROSS=['single','fedrag_al','ragroute_al','central','ev','ans1','ours']+ABL[1:]
ARMS=set(MAIN+FACT+ABL)
LIB=['东城分局警务资料室','西城分局警务资料室','警官学院图书馆','市局法制资料室','市局图书馆']
TASKS=[
 ('查找一份资料记载的时间、金额或人员等事实','定位指定案例和所问属性'),
 ('查明案情、金额及虚构规范对应的条款和处理方式','依据案情续查规范'),
 ('查找同一人员涉及的其他案例及共同手法','将上一步查得的人员用于后续检索'),
 ('合并正文事实与附图转写中的车牌、衣着等信息','核对图文两种来源'),
 ('按指定条件汇集涉及 3 至 6 份资料的案例信息','核查列举是否完整'),
 ('核实接警时间和教学案例中的嫌疑人姓名','合并分散在两馆的独立事实'),
 ('核实两名当事人的角色、所引细则题名及归档分类号','依据已查明的题名向其他馆续查'),
 ('逐案列明完整案号与报警人姓名','保持两个查询对象与答复的对应关系')]
def fmt(x,n=4):
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-n),rounding=ROUND_HALF_UP))
def avg(a,k):return statistics.fmean(float(x[k]) for x in a)
def build():
    data=read(RELEASE/'benchmark.json.gz')
    qs=data['test.json']
    z=rows(DEST/'test_items.csv')
    summaries={(x['method'],x['subgroup']):x for x in rows(DEST/'test_汇总.csv')}
    groups=defaultdict(list)
    for x in z:
        for s in ['全体',x['category'],'跨馆120'if x['strict']!=''else '常规200']:
            groups[x['method'],s].append(x)
    assert set(m for m,s in groups)==ARMS and len(z)==4800
    assert set(groups)==set(summaries)
    for g,a in groups.items():
        r=summaries[g]
        assert len(a)==int(r['n'])
        for k in ['fac_f1','upload','precision','recall','total_bytes','text_calls','ordinary','strict']:
            if r[k]!='':assert close(avg(a,k),r[k]),(g,k)
        if r['strict_sum']!='':assert int(r['strict_sum'])==sum(int(t['strict'])for t in a)
    def A(m,k='fac_f1',s='全体'):
        return avg(groups[m,s],k)
    en=defaultdict(list)
    with gzip.open(PUBLIC/'supplement/reference/history.csv.gz','rt',encoding='utf-8-sig') as f:
        for x in csv.DictReader(f):
            if x['dataset']!='2w17':continue
            m='fedrag' if x['method']=='fedrag_o'else x['method']
            for s in ('all',x['category']):en[m,s].append(x)
    def B(m,k='score',s='all'):return avg(en[m,s],k)
    for x in rows(DEST/'英文历史700题.csv'):
        m='fedrag'if x['method']=='fedrag_o'else x['method']
        s=x['category']
        assert len(en[m,s])==int(x['n'])==len(set(y['qid']for y in en[m,s]))
        for k in ['score','em','upload','overlap','longest']:assert close(x[k],B(m,k,s))
    obs={}
    for m in MAIN[:4]+['ours','ev']:
        raw=rows(DEST/('原文重合_'+m+'.csv'))
        a={x['qid']:x for x in groups[m,'全体']}
        assert len(raw)==len(set(x['qid']for x in raw))==320
        for r in raw:
            u=int(r['upload'])
            assert u==int(a[r['qid']]['upload'])
            assert int(r['longest'])<=int(r['covered'])<=u
            assert close((int(r['covered'])/u if u else 0),r['share'])
        obs[m]=raw
    assert [sum(x['category']==c for x in qs)for c in K]==[40]*8
    tables=[]
    def add(title,cols,content):
        assert all(len(line)==len(cols)for line in content)
        tables.append((title,cols,content))
    add('PSLib-QA 的问题类型和测试目的',['问题类型','题数','问题内容','测试目的'],[[LABEL[k],40,*t]for k,t in zip(K,TASKS)])
    lib=[]
    for i,name in enumerate(LIB,1):
        n='N'+str(i)
        docs=data['docs.json'][n]
        base=read(BASE/n/'docs.json')
        assert all(d in docs for d in base)
        lib.append([n,name,len(base),len(docs)-len(base),len(docs),sum(len(d.get('images',[]))for d in docs)])
    lib.append(['合计','—']+[sum(row[j]for row in lib) for j in range(2,6)])
    assert lib[-1][2:]==[515,1048,1563,174]
    add('中文实验的馆藏分布',['编号','节点','基础文献 / 篇','新增文献 / 篇','入库文献 / 篇','附图 / 幅'],lib)
    add('对比实验结果',['方法','中文 Fac-F1','英文 EM','英文 F1'],
        [['单节点参照'if m=='single'else NAMES[m],fmt(A(m)),fmt(B(m,'em')),fmt(B(m))]for m in MAIN])
    overlap=[]
    for lang in ['PSLib-QA','2WikiMultiHopQA']:
        for m in MAIN[:4]+['ours','ev']:
            U,S,L=(A(m,'upload'),avg(obs[m],'share'),avg(obs[m],'longest'))if lang=='PSLib-QA'else (B(m,'upload'),B(m,'overlap'),B(m,'longest'))
            overlap.append([lang,NAMES[m],fmt(U,1),fmt(S,4),fmt(L,1)])
    add('每题跨馆上传量及原文重合情况',['数据集','方法','上传字符','原文重合比例','最长连续覆盖字符'],overlap)
    add('中文消融结果（Fac-F1）',['问题类型','完整方法','去分步','去对象拆分','去标识符加权','去置信度','去答案校验'],
        [[LABEL.get(k,k)]+[fmt(A(m,'fac_f1',k))for m in ABL]for k in K+['全体']])
    add('英文消融结果（F1，历史实现）',['问题类型','完整方法','去对象拆分','去分步','一次下发'],
        [[EN[k]]+[fmt(B(m,'score',k)) for m in ['ours','nopar','nostep','ans1']]for k in EN])
    add('推理方式与下发方式的析因实验',['下发方式','回传内容','中文 Fac-F1','英文 F1','中文上传字符','英文上传字符','中文文本调用次数'],
        [['一次'if m.endswith('1')else '按结构','答复'if m in ('ans1','ours')else '证据',fmt(A(m)),fmt(B(m)),fmt(A(m,'upload'),1),fmt(B(m,'upload'),1),fmt(A(m,'text_calls'),2)]for m in FACT])
    cross=[]
    for m in CROSS:
        v=[sum(int(t['strict'])for t in groups[m,c]) for c in K[-3:]]
        assert sum(v)==int(summaries[m,'跨馆120']['strict_sum'])
        cross.append([NAMES[m],*v,sum(v),fmt(sum(v)*100/120,1)+'%',fmt(A(m,'fac_f1','跨馆120'))])
    add('120 道跨馆协作题的严格答全情况',['方法','互补','依赖','多对象','答全题数','答全率','Fac-F1'],cross)
    out=DEST/'tables'
    out.mkdir(exist_ok=True)
    blocks=[]
    for i,(title,cols,values)in enumerate(tables,1):
        table(out/f'table{i}.csv',[dict(zip(cols,x))for x in values])
        lines=[cols,['---']*len(cols),*values]
        blocks.append('### 表'+str(i)+'　'+title+'\n\n'+'\n'.join('| '+' | '.join(map(str,x))+' |' for x in lines))
    (out/'tables.md').write_text('\n\n'.join(blocks)+'\n',encoding='utf-8')
    print('8 tables verified and saved to work/study320-verify/tables/')
    return blocks
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without -O')
    verify()
    build()
