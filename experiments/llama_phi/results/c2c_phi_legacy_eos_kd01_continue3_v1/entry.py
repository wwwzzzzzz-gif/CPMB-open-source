import os,sys,runpy
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
os.environ['C2C_LEGACY_DATASET']=sys.argv[sys.argv.index('--dataset')+1] if '--dataset' in sys.argv else 'qasper'
import phi_c2c_compat
import combined_training
mode=sys.argv.pop(1)
modules={'build_cache':'cpmb.train.build_c2c_question_kv_cache','train_qasper':'cpmb.train.train_c2c_qasper','eval_qasper_legacy':'cpmb.eval.eval_c2c_qasper'}
try:
 if mode in modules:runpy.run_module(modules[mode],run_name='__main__')
 else:raise ValueError('Use prepared task_runner.py for MCQA train/eval; no formal command invoked by default')
finally:phi_c2c_compat.save_audit(mode)
