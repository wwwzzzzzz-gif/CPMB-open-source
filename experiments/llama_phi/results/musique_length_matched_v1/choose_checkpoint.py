import json,time
from pathlib import Path
r=Path(__file__).resolve().parent;a=json.loads((r/'initial/summary.json').read_text());b=json.loads((r/'formal/verified.json').read_text());new=b['best_validation_f1']>a['f1'];selection={'selected':'long_trained' if new else 'initial_original_adaptation','initial_long_validation_f1':a['f1'],'trained_best_long_validation_f1':b['best_validation_f1'],'trained_best_step':b['best_step'],'rule':'higher F1 on independent long validation; ties retain initial checkpoint','timestamp':time.time()};(r/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
if new:(r/'evaluate_new_checkpoint').write_text('yes\n')
print(selection)
