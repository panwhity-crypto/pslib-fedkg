"""Run all local audits from a clean checkout. No model calls, even with --full."""
import os,sys,subprocess
from paths320 import HERE,PUBLIC,read,sha,rows

def main():
    if not __debug__ or sys.argv[1:] not in ([],['--full']):
        raise SystemExit('python -X utf8 study320/replicate320.py [--full]')
    root=PUBLIC/'work'/'study320-verify'
    run=root/'rebuilt'
    env=os.environ.copy()
    for key in ['DASHSCOPE_API_KEY','STUDY320_STATIC','PYTHONOPTIMIZE']:
        env.pop(key,None)
    env.update(PYTHONHASHSEED='47',STUDY320_HOME=str(run),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    steps=['supplement/reproduce.py','study320/design320.py','study320/offline320.py','study320/language320.py',
           'study320/tables320.py','study320/trace320.py','study320/stress320.py','study320/review320.py --archive']
    if '--full'in sys.argv:
        steps+=['study320/portable320.py --stats','study320/diagnostics320.py --archive','study320/tests320.py']
    for task in steps:
        print('>',task,flush=True)
        subprocess.run([sys.executable,'-B',*([] if '--full' in sys.argv else ['-S']),'-X','utf8',*task.split()],cwd=PUBLIC,env=env,check=True)
    ref=HERE/'reference'
    lock=read(ref/'frozen.json')['fingerprint']
    assert sha(run/'题库'/'manifest.json')==lock['manifest']
    for name,h in read(run/'题库'/'manifest.json').items():assert sha(run/'题库'/name)==h
    assert sha(run/'题库'/'manifest.json')==sha(root/'benchmark'/'manifest.json')
    orig=read(ref/'details.json.gz')
    for p in (run/'统计').glob('*.csv'):
        if p.name in orig:assert rows(p)==orig[p.name],p.name
    index=read(ref/'index.json')
    for name,h in index['files'].items():assert sha(ref/name)==h,name
    assert (run/'逐题核查.html').is_file()
    if '--full'in sys.argv:
        for name in ['结构敏感性','题型份额敏感性','相同检索记录','删组敏感性','结构触发与误拆']:
            assert rows(root/(name+'.csv'))==orig[name+'.csv'],name
    print('PASS:',index['version'])
    print('Outputs: work/study320-verify/tables/tables.md and work/study320-verify/rebuilt/逐题核查.html')
if __name__=='__main__':main()
