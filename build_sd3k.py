import sys,json,os
sys.path.insert(0,'src')
import fk16,llm
root='data/sd3'
for n in ['N1','N2','N3','N4','N5']:
    fk16.build_node(n,json.load(open(f'{root}/{n}/docs.json')),root,'zh','index/sd3')
    print(n,'built spent',round(llm.spent(),3),flush=True)
