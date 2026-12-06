"""VCAT 0.3j one-command Windows setup, regression tests and experiments."""
import argparse, datetime, importlib.util, json, os, shutil, sys, venv, subprocess
from pathlib import Path
from run_robustness import ROOT, PYTHON, command, prepare_native
SCRIPT=Path(__file__).resolve(); DATA=ROOT/'vcat_data/teacher_ru_v04.jsonl'; PROBE=ROOT/'vcat_data/core_order_v01.jsonl'

def plan(a,run):
    py=[PYTHON,'-u'];core=ROOT/'research/vcat/trace_core.py';lu=ROOT/'research/vcat/language_units.py';common=['--device',a.device,'--threads',str(a.threads)]
    tasks=[('Held-out pair copy: original topology, trainable core, three controls',py+[core,*common,'experiment','--data',PROBE,'--profile','small','--vocab','300','--epochs',str(a.probe_epochs),'--batch','8','--lr','.008','--eval-every','5','--max-new','8','--out',run/'probe'])]
    if not a.probe_only:
        tasks += [('Original local Code SGD, without auxiliary context head',py+[lu,*common,'train','--data',DATA,'--profile',a.profile,'--vocab','768','--context','0','--batch',str(a.batch),'--epochs',str(a.epochs),'--head-lr','.1','--out',run/'legacy']),('Evaluate original reference',py+[lu,*common,'evaluate','--checkpoint',run/'legacy/best.units.npz','--data',DATA,'--split','test','--batch',str(a.batch),'--out',run/'legacy_test.json']),('Core-only Russian language experiment',py+[core,*common,'experiment','--data',DATA,'--profile',a.profile,'--vocab','768','--epochs',str(a.epochs),'--batch',str(a.batch),'--lr',str(a.lr),'--eval-every','2','--out',run/'language']),('Sample core-only generation',py+[core,*common,'chat','--checkpoint',run/'language/trace/best.core.npz','--prompt','Что такое Луна?'])]
    return tasks

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--threads',type=int,default=4);p.add_argument('--epochs',type=int,default=8);p.add_argument('--probe-epochs',type=int,default=40);p.add_argument('--batch',type=int,default=16);p.add_argument('--lr',type=float,default=.003);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--profile',choices=['small','nano'],default='nano');p.add_argument('--skip-native',action='store_true');p.add_argument('--probe-only',action='store_true');p.add_argument('--plan',action='store_true');a=p.parse_args()
    if not(1<=a.threads<=32 and 1<=a.epochs<=200 and 1<=a.probe_epochs<=200 and 1<=a.batch<=64 and 0<a.lr<=.1):p.error('Invalid experiment arguments')
    os.chdir(ROOT);os.environ.update(PYTHONUNBUFFERED='1',PYTHONUTF8='1',PYTHONIOENCODING='utf-8',VCAT_ENGINE='packed',VCAT_CPU_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');os.environ.pop('VCAT_RUNTIME_BATCH',None)
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    run=ROOT/'vcat_runs'/('core03j_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if a.plan:
        for title,args in plan(a,run):print(title,subprocess.list2cmdline([str(x) for x in args]))
        return
    if not all(p.is_file() for p in (DATA,PROBE,ROOT/'pyproject.toml')):raise RuntimeError('Extract into existing VECTRA repository with 0.3i')
    if Path(sys.prefix).resolve()!=(ROOT/'.venv').resolve():
        if not PYTHON.is_file():
            if sys.version_info[:2]!=(3,11):raise RuntimeError('Python 3.11 required')
            venv.EnvBuilder(with_pip=True).create(ROOT/'.venv')
        command([PYTHON,'-u',SCRIPT,*sys.argv[1:]]);return
    run.mkdir(parents=True,exist_ok=False);logpath=run/'run.log';summary={'status':'running','log':str(logpath),'options':vars(a)}
    print('Run directory:',run,flush=True)
    with logpath.open('w',encoding='utf8') as log:
        try:
            if importlib.util.find_spec('torch') is None:
                index='https://download.pytorch.org/whl/cu118' if os.name=='nt' and shutil.which('nvidia-smi') else 'https://download.pytorch.org/whl/cpu'
                command([PYTHON,'-m','pip','install','torch==2.7.1','--index-url',index],log)
            if importlib.util.find_spec('numpy') is None:command([PYTHON,'-m','pip','install','numpy>=1.26'],log)
            if importlib.util.find_spec('vectra') is None:command([PYTHON,'-m','pip','install','-e','.'],log)
            command([PYTHON,'-m','pip','check'],log)
            command([PYTHON,'-c','import torch,numpy,vectra; print("Torch",torch.__version__,"NumPy",numpy.__version__,"CUDA",torch.cuda.is_available(),"SDK",vectra.__file__)'],log)
            if a.device=='cuda':
                import torch
                if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; use --device cpu')
            prepare_native(log,a.skip_native)
            command([PYTHON,'-u','-m','unittest','discover','-s','research/vcat','-p','test*.py','-v'],log)
            for title,args in plan(a,run):
                line='\n=== '+title+' ===';print(line,flush=True);log.write(line+'\n');log.flush();command(args,log)
            summary.update(status='completed',probe=str(run/'probe/core_report.json'))
            if not a.probe_only:summary.update(language=str(run/'language/core_report.json'),legacy=str(run/'legacy_test.json'))
            print('Completed. Send run.log, summary.json and core_report.json files:',run,flush=True)
        except BaseException as e:
            summary.update(status='failed',error=str(e));log.write('\nFAILED: '+str(e)+'\n');log.flush();raise
        finally:(run/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':main()
