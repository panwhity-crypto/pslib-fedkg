"""Fast invariants with synthetic records. No API calls."""
import unittest,json,tempfile,sys
from types import SimpleNamespace
from pathlib import Path
import local_model as m
m.install()
from method320 import build,check_entity,focus
import fac320
from execute320 import evaluate

class Unit(unittest.TestCase):
    def setUp(self):
        self.lib=build()
        self.tr=self.lib.new_trace()
        self.q='案号DC-2001-1166，案号XC-2002-7058，分别列出两份材料的编写人。'
        self.ct='【原文片段】\nDC-2001-1166。报警人是刘某年。该材料注明犯罪嫌疑人为陈某峰。编者依据《城区档案办法》。'
    def test_separate(self):
        x=self.lib.compose(self.q,'第1步：DC-2001-1166的编写人是谁？\n结论：编写人为张某眉。\n第2步：XC-2002-7058的编写人是谁？\n结论：编写人为郑某艺。','zh',self.tr)
        self.assertEqual(x,'DC-2001-1166的编写人为张某眉；XC-2002-7058的编写人为郑某艺。')
    def test_conflict(self):
        self.assertFalse(check_entity('报警人','陈某峰',self.ct))
        self.assertFalse(check_entity('犯罪嫌疑人姓名','刘某年',self.ct))
        self.assertTrue(check_entity('嫌疑人','陈某峰',self.ct))
        self.assertTrue(check_entity('报案人','刘某年',self.ct))
        self.assertFalse(check_entity('编号','AB-885995',self.ct))
        self.assertFalse(check_entity('书名','《其他馆的文件》',self.ct))
    def test_valid_survives_other_invalid(self):
        self.lib.C=lambda *a,**k:json.dumps(dict(complete=False,facts=[
            dict(field='登记日期',value='未载明'),dict(field='报警人',value='陈某峰'),
            dict(field='犯罪嫌疑人',value='陈某峰'),dict(field='备注',value=None)]))
        x=self.lib.read_fields(self.lib.answer_prompt(self.q,self.ct,'zh'),self.tr,'node','qwen-flash','zh')
        self.assertEqual(x,'部分：犯罪嫌疑人为陈某峰。')
    def test_malformed(self):
        self.lib.C=lambda *a,**k:'{'
        x=self.lib.read_fields(self.lib.answer_prompt(self.q,self.ct,'zh'),self.tr,'node','qwen-flash','zh')
        self.assertEqual(x,self.lib.INSUFF)
        self.assertIn('invalid_fact_schema',self.tr['flags'])
    def test_reference(self):
        x=self.lib.rewrite('按上一步的结果可以借阅几天？',self.ct,'zh',self.tr,prev='文件为《城区档案办法》。')
        self.assertEqual(x,'按《城区档案办法》可以借阅几天？')
    def test_only_retrieved_material(self):
        node=SimpleNamespace(chunk_by_id={'a':dict(doc_id='a',title='DC-2001-1166',text='abc'),
                          'b':dict(doc_id='b',title='XC-2001-1111',text='other')})
        c=dict(chunks=['a','b'],entities=[],images=[],relations=[])
        self.assertEqual(focus(self.lib,node,self.q,c)['chunks'],['a'])
        c['chunks']=['b']
        self.assertEqual(focus(self.lib,node,self.q,c)['chunks'],['b'])
    def test_partial_confidence(self):
        a=[dict(node='N7',answer='部分：标题为《工作办法》。',conf=.25)]
        self.assertEqual(self.lib.aggregate(self.q,a,'zh',{},self.tr),self.lib.NONE_ANS['zh'])
        a[0]['conf']=.45
        self.assertEqual(self.lib.aggregate(self.q,a,'zh',{},self.tr),a[0]['answer'])
        self.assertEqual(set(self.lib.release_check(dict(a[0],ctx='local'))),{'node','answer','conf'})
    def test_preserve_metric(self):
        orig=fac320.chat
        try:
            fac320.chat=lambda prompt,**kw:('{"claims":["a","b"]}' if '原子事实' in prompt else '{"verdicts":[1,0]}')
            self.assertEqual(fac320.fac_f1('甲','乙',m.EVAL_MODEL,self.q),.5)
            self.assertEqual(evaluate(dict(question=self.q,answer='乙'),'甲',fac320)['fac_f1'],.5)
        finally:fac320.chat=orig
    def test_partial_explicit_role(self):
        from method320 import explicit_people
        q='DC-2001-1166何时接报？谁是嫌疑人？'
        ct='【原文片段】\n<DC-2001-1166记录>\n接张某乐报警。嫌疑人是陈某峰。\n<XC-2002-9660记录>\n嫌疑人是刘某可。'
        self.assertEqual(explicit_people(q,ct),{'嫌疑人':'陈某峰'})
        self.assertEqual(explicit_people(q,ct.replace('接张某乐报警','嫌疑人是张某乐')), {})
        self.assertEqual(explicit_people('DC-2001-1166报警人陈述的损失是多少？',ct),{})
        self.lib.C=lambda *a,**k:'{"facts":[],"complete":false}'
        x=self.lib.read_fields(self.lib.answer_prompt(q,ct,'zh'),self.tr,'node','qwen-flash','zh')
        self.assertEqual(x,'部分：嫌疑人为陈某峰。')
        self.assertFalse(check_entity('所引资料','《DC-2001-1166记录》',ct))
    def test_person_dependency(self):
        from method320 import explicitly_linked
        q='记录DC-2001-1166的嫌疑人还涉及哪些案件？'
        a,b=self.lib.plan(q,'zh',self.tr)
        self.assertIn('DC-2001-1166',a)
        self.assertNotIn('DC-2001-1166',b)
        z=self.lib.rewrite(b,'','zh',self.tr,q0=q,prev='嫌疑人为张某乐。')
        self.assertIn('张某乐',z)
        ct='【原文片段】\n<DC-2001-1166记录>\n嫌疑人是张某乐。\n<XC-2002-9660记录>\n报警人是张某乐。'
        self.assertEqual(explicitly_linked(z,ct),['DC-2001-1166'])
    def test_document_and_item_numbers(self):
        from method320 import explicitly_linked
        ct='【原文片段】\n<AB-2001-1101记录>\n嫌疑人是刘某海。附图编号 PT-2001-5123-08。'
        q='刘某海作为嫌疑人的案件编号有哪些？'
        self.assertEqual(explicitly_linked(q,ct),['AB-2001-1101'])
        self.assertEqual(explicitly_linked(q,ct+' 另案 CD-2002-2317。'),[])
    def test_merge(self):
        from method320 import safe_merge
        candidates=[dict(answer='部分：报警人为宋某华。'),dict(answer='部分：嫌疑人为易某霞。')]
        self.assertEqual(safe_merge(candidates),'报警人为宋某华；嫌疑人为易某霞。')
        self.assertEqual(safe_merge(candidates+[dict(answer='报警人为张某林。')]),'')
    def test_budget(self):
        import budget_client as b
        import os,sqlite3
        env=os.environ.pop('DASHSCOPE_API_KEY',None)
        ledger=b.LEDGER
        try:
            with tempfile.TemporaryDirectory() as d:
                b.LEDGER=Path(d)/'mock.sqlite'
                os.environ['DASHSCOPE_API_KEY']='sk-'+'offline'*4
                client=b.Client("main")
                client.reserve('qwen-flash','fake','id',1,9.0)
                with self.assertRaises(b.Stop):client.reserve('qwen-flash','fake','id2',1,1.01)
                self.assertEqual(client.costs()[0],9.0)
                client.db.close()
        finally:
            b.LEDGER=ledger
            if env:os.environ['DASHSCOPE_API_KEY']=env

if __name__=='__main__':unittest.main()
