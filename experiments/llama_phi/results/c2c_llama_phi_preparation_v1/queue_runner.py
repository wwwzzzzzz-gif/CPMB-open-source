"""Sequential durable experiment queue. Run once; stop and record any failed stage."""
import os, sys, json, time, subprocess, traceback, fcntl, hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT = Path(__file__).resolve().parent
PYTHON = '/root/autodl-tmp/CPMB_phi/venv/bin/python'
sys.path.insert(0, str(ROOT/'src'))
from cpmb.eval.metrics import compute_token_f1, compute_exact_match

def now(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    temp.replace(path)
def load_rows(path): return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def rescore(dataset):
    folder = ROOT/'runs/Qasper/eval'/dataset
    predictions = load_rows(folder/'predictions.jsonl')
    references = load_rows(ROOT/'data'/dataset/'test.jsonl')
    reference_map = {str(r.get('id',r.get('sample_id'))):r for r in references}
    assert len(reference_map)==len(references)
    scores, seen = [],set()
    for row in predictions:
        ident = str(row.get('id',row.get('sample_id')))
        if ident not in reference_map or ident in seen: raise ValueError('Unknown or duplicate prediction ID: '+ident)
        seen.add(ident); source=reference_map[ident]
        aliases=source.get('answers')
        if not isinstance(aliases,list) or not aliases: aliases=[source['answer']]
        assert all(isinstance(a,str) for a in aliases)
        raw=row['raw_prediction']
        scores.append({'id':ident,'raw_prediction':raw,'gold_answers':aliases,
                       'f1':max(compute_token_f1(raw,a) for a in aliases),
                       'exact_match':max(compute_exact_match(raw,a) for a in aliases)})
    assert len(scores)==len(references) and seen==set(reference_map)
    (folder/'predictions.scored.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+chr(10) for r in scores))
    write(folder/'summary.json',{'dataset':dataset,'total':len(scores),'f1':sum(r['f1'] for r in scores)/len(scores),
                                'exact_match':sum(r['exact_match'] for r in scores)/len(scores),
                                'scoring':'whole-output max-alias token F1; no answer cleaning',
                                'checkpoint':str(ROOT/'runs/Qasper/checkpoint_best.pt')})

def summarize():
    rows=[]
    for dataset, expected in [('OpenBookQA',500),('ARC-C',1172),('MMLU-R-Aux',1079)]:
        folder=ROOT/'runs'/dataset/'formal'; summary=json.loads((folder/'summary.json').read_text())
        predictions=load_rows(folder/'predictions.jsonl')
        refs=load_rows(ROOT/'data'/dataset/'test.jsonl')
        assert len(predictions)==summary['total']==expected
        assert {str(r['id']) for r in predictions}=={str(r['id']) for r in refs}
        rows.append({'dataset':dataset,'metric':'Accuracy','value':summary['accuracy'],'n':expected,'path':str(folder/'summary.json')})
    for dataset,expected in [('Qasper',1451),('2Wiki',200),('HotpotQA',200),('MuSiQue',200)]:
        folder=ROOT/'runs/Qasper/eval'/dataset; summary=json.loads((folder/'summary.json').read_text())
        assert summary['total']==expected
        rows.append({'dataset':dataset,'metric':'F1','value':summary['f1'],'n':expected,'path':str(folder/'summary.json')})
    transfer=sum(r['value'] for r in rows if r['dataset'] in ['2Wiki','HotpotQA','MuSiQue'])/3
    rows.append({'dataset':'Transfer Avg.','metric':'Mean F1','value':transfer,'n':600})
    write(ROOT/'final_results.json',{'finished_at':now(),'model_pair':'Llama-3.1-8B-Instruct -> Phi-3.5-mini-instruct','implementation':'project-internal C2C-style legacy_low_rank64','rows':rows})
    lines=['# C2C Llama → Phi 最终结果', '', '完成时间：'+now(), '', '| 数据集 | 指标 | 结果 | 测试题数 |', '|---|---|---:|---:|']
    lines += ['| '+r['dataset']+' | '+r['metric']+' | '+format(r['value'],'.6f')+' | '+str(r['n'])+' |' for r in rows]
    lines += ['', 'Seed 42；训练3轮，按验证集选择checkpoint；后三项使用同一Qasper接口直接迁移。', '该结果为项目内C2C-style适配，未匹配全部训练参数/搜索预算。']
    (ROOT/'final_results.md').write_text(chr(10).join(lines)+chr(10))

def main():
    lock=(ROOT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state_path=ROOT/'queue_state.json'
    if state_path.exists(): raise FileExistsError('Refusing duplicate queue execution')
    manifest=json.loads((ROOT/'data_manifest.json').read_text())
    for split_map in manifest.values():
        for entry in split_map.values():
            f=Path(entry['prepared_path']); assert hashlib.sha256(f.read_bytes()).hexdigest()==entry['sha256']
    commands=json.loads((ROOT/'run_commands.json').read_text())['commands']
    stages=[]
    for ds in ['OpenBookQA','ARC-C','MMLU-R-Aux']:
        stages += [(ds+'_train',commands[ds]['train']), (ds+'_test',commands[ds]['eval'])]
    stages += [('Qasper_cache_train',commands['Qasper_cache_train']),('Qasper_cache_validation',commands['Qasper_cache_validation']),('Qasper_train',commands['Qasper_train'])]
    for ds in ['Qasper','2Wiki','HotpotQA','MuSiQue']:
        stages += [(ds+'_test',commands[ds+'_eval']),(ds+'_rescore',[PYTHON,str(ROOT/'queue_runner.py'),'--rescore',ds])]
    stages.append(('final_summary',[PYTHON,str(ROOT/'queue_runner.py'),'--summarize']))
    state={'status':'running','started_at':now(),'pid':os.getpid(),'stage_count':len(stages),'completed':[]}
    env=dict(os.environ,PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',C2C_PHI_BACKEND='sdpa',C2C_NATIVE_STOPS='1',C2C_GRADIENT_CHECKPOINTING='0')
    try:
        for index,(name,cmd) in enumerate(stages):
            if name=='Qasper_train' and (ROOT/'runs/Qasper').exists(): raise FileExistsError('Refusing overwrite of Qasper training output')
            log=ROOT/'queue_logs'/(str(index+1).zfill(2)+'_'+name+'.log'); log.parent.mkdir(exist_ok=True)
            state.update({'stage':name,'stage_index':index+1,'stage_started_at':now(),'log':str(log),'command':cmd});write(state_path,state)
            print(now(), 'START', index+1, name, flush=True)
            started=time.monotonic()
            with log.open('x') as handle:
                child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=handle,stderr=subprocess.STDOUT)
                state['child_pid']=child.pid;write(state_path,state);code=child.wait()
            if code: raise RuntimeError(name+' exited '+str(code)+'; see '+str(log))
            state['completed'].append({'stage':name,'finished_at':now(),'seconds':time.monotonic()-started,'log':str(log)});write(state_path,state)
            print(now(), 'DONE', name, flush=True)
        state.update({'status':'complete','finished_at':now()});write(state_path,state)
    except BaseException as exc:
        state.update({'status':'failed','failed_at':now(),'error':str(exc)});write(state_path,state);traceback.print_exc();raise

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--rescore': rescore(sys.argv[2])
    elif len(sys.argv)>1 and sys.argv[1]=='--summarize': summarize()
    else: main()
