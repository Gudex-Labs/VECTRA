"""Windows one-command VCAT 0.3g setup, regression tests, training, evaluation, logs."""
import argparse, datetime, importlib.util, json, os, shutil, subprocess, sys, venv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SCRIPT=Path(__file__).resolve()
PYTHON=ROOT/'.venv'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
DATA=ROOT/'vcat_data/teacher_ru_v04.jsonl'

def command(args, log=None):
    args=[str(a) for a in args]; msg='> '+subprocess.list2cmdline(args);print(msg,flush=True)
    if log:log.write(msg+'\n');log.flush()
    with subprocess.Popen(args,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1) as p:
        for line in p.stdout:
            print(line,end='',flush=True)
            if log:log.write(line);log.flush()
        rc=p.wait()
    if rc:raise RuntimeError(f'Command failed ({rc}): {args[0]} {args[1:3]}')

def find_dll(name,folder):
    p=ROOT/'build'/folder/'Release'/name
    if p.is_file():return p
    return next(iter((ROOT/'build'/folder).rglob(name)),None)

def prepare_native(log,skip):
    if os.name!='nt' or skip:return
    cpu=find_dll('vcat_native_cpu.dll','vcat-native-avx2');cuda=find_dll('vcat_native_cuda.dll','vcat-native-cuda')
    if not cpu:
        command(['cmake','-S','research/vcat/native_cpu','-B','build/vcat-native-avx2','-G','Visual Studio 17 2022','-A','x64','-DVCAT_AVX2=ON'],log)
        command(['cmake','--build','build/vcat-native-avx2','--config','Release'],log);cpu=find_dll('vcat_native_cpu.dll','vcat-native-avx2')
    if not cpu:raise RuntimeError('Native CPU DLL missing after build')
    os.environ['VCAT_NATIVE_LIB']=str(cpu)
    import torch
    if torch.cuda.is_available():
        if not cuda:
            default=Path(os.environ.get('ProgramFiles',r'C:\Program Files'))/'NVIDIA GPU Computing Toolkit/CUDA/v12.9'
            root=Path(os.environ.get('CUDA_PATH_V12_9',str(default)))
            if not (root/'bin/nvcc.exe').is_file():raise RuntimeError('CUDA Toolkit 12.9 is required to build CUDA DLL. Install Toolkit or run --skip-native for CPU-only experiment.')
            os.environ.update(CUDA_PATH=str(root),CUDA_PATH_V12_9=str(root),PATH=str(root/'bin')+os.pathsep+os.environ['PATH'])
            command(['cmake','--fresh','-S','research/vcat/native_cuda','-B','build/vcat-native-cuda','-G','Visual Studio 17 2022','-A','x64','-T','cuda=12.9','-DCMAKE_CUDA_ARCHITECTURES=61'],log)
            command(['cmake','--build','build/vcat-native-cuda','--config','Release'],log);cuda=find_dll('vcat_native_cuda.dll','vcat-native-cuda')
        if not cuda:raise RuntimeError('Native CUDA DLL missing after build')
        os.environ['VCAT_CUDA_LIB']=str(cuda)

def plan(a,run,base):
    py=[PYTHON,'-u']; lu=ROOT/'research/vcat/language_units.py'; dec=ROOT/'research/vcat/local_decoder.py';data=DATA;local=py+[dec,'--device','cpu','--threads',str(a.threads),'--base',base]
    commands=[]
    if not base.is_file():commands.append(('Train BPE reference',py+[lu,'--device','cpu','--threads',str(a.threads),'train','--data',data,'--vocab','768','--context','256','--batch','16','--epochs','4','--head-lr','0.1','--out',base.parent]))
    commands.extend([('Micro overfit (training set only)',local+['train','--data',data,'--epochs','80','--batch','64','--micro','8','--lr','.008','--out',run/'micro']),('Train local decoder',local+['train','--data',data,'--epochs',str(a.epochs),'--batch','256','--out',run/'decoder']),('Evaluate test split',local+['evaluate','--decoder',run/'decoder/best.decoder.npz','--data',data,'--split','test','--out',run/'test.json']),('Chat sample',local+['chat','--decoder',run/'decoder/best.decoder.npz','--prompt','Что такое Луна?'])]);return commands

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--threads',type=int,default=4);p.add_argument('--epochs',type=int,default=20);p.add_argument('--retrain-base',action='store_true');p.add_argument('--skip-native',action='store_true',help='Skip auto-building native libraries; run tests anyway, report skips');p.add_argument('--plan',action='store_true',help='Print steps without modifying environment');a=p.parse_args()
    if not 1<=a.threads<=32 or not 1<=a.epochs<=1000:p.error('Invalid threads/epochs')
    os.chdir(ROOT);os.environ.update(PYTHONUNBUFFERED='1',PYTHONUTF8='1',PYTHONIOENCODING='utf-8',VCAT_ENGINE='packed',VCAT_CPU_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');os.environ.pop('VCAT_RUNTIME_BATCH',None)
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    run=ROOT/'vcat_runs'/('local03g_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    old=ROOT/'vcat_runs/context03f/best.units.npz';base=old if not a.retrain_base and old.is_file() else run/'base/best.units.npz'
    if a.plan:
        print('Setup .venv, verify dependencies, native libraries, run unittest, then:')
        for name,cmd in plan(a,run,base):print(name,subprocess.list2cmdline([str(x) for x in cmd]));
        return
    if not DATA.is_file() or not (ROOT/'pyproject.toml').is_file():raise RuntimeError('Extract patch into existing VECTRA repo with 0.3f and SDK')
    if Path(sys.prefix).resolve()!=(ROOT/'.venv').resolve():
        if not PYTHON.is_file():
            if sys.version_info[:2]!=(3,11):raise RuntimeError('Python 3.11 required to create environment')
            venv.EnvBuilder(with_pip=True).create(ROOT/'.venv')
        command([PYTHON,'-u',SCRIPT,*sys.argv[1:]]);return
    run.mkdir(parents=True,exist_ok=False);logpath=run/'run.log';print('Run directory:',run,flush=True)
    with logpath.open('w',encoding='utf8') as log:
        try:
            if importlib.util.find_spec('torch') is None:
                index='https://download.pytorch.org/whl/cu118' if os.name=='nt' and shutil.which('nvidia-smi') else 'https://download.pytorch.org/whl/cpu'
                command([PYTHON,'-m','pip','install','torch==2.7.1','--index-url',index],log)
            if importlib.util.find_spec('numpy') is None:command([PYTHON,'-m','pip','install','numpy>=1.26'],log)
            if importlib.util.find_spec('vectra') is None:command([PYTHON,'-m','pip','install','-e','.'],log)
            command([PYTHON,'-m','pip','check'],log)
            command([PYTHON,'-c','import torch,numpy,vectra; print("Torch",torch.__version__,"NumPy",numpy.__version__,"CUDA",torch.cuda.is_available(),"SDK",vectra.__file__)'],log)
            prepare_native(log,a.skip_native)
            command([PYTHON,'-u','-m','unittest','discover','-s','research/vcat','-p','test*.py','-v'],log)
            if base==old:
                # Existing 0.3f checkpoint has no dataset hash; reuse explicitly and record its file hash in decoder report.
                import numpy as np
                with np.load(base,allow_pickle=False) as f:m=json.loads(str(f['meta']))
                if m.get('format')!='vcat-language-0.3f' or m.get('context')!=256 or m.get('fixture'):raise RuntimeError('Existing base incompatible; run --retrain-base')
                print('Reusing existing BPE+Context checkpoint:',base,flush=True);log.write('Reusing existing base; prior data provenance not independently verified.\n');log.flush()
            for title,args in plan(a,run,base):print('\n=== '+title+' ===',flush=True);log.write('\n=== '+title+' ===\n');log.flush();command(args,log)
            summary={'status':'completed','base':str(base),'micro':str(run/'micro/report.json'),'decoder':str(run/'decoder/best.decoder.npz'),'test':str(run/'test.json'),'log':str(logpath)}
            (run/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8');print('\nCompleted. Send test.json and run.log:',run,flush=True)
        except BaseException as e:
            print('FAILED:',str(e),flush=True);log.write('\nFAILED: '+str(e)+'\n');log.flush();raise
if __name__=='__main__':main()
