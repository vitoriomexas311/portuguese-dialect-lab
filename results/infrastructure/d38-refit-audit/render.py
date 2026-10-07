"""Render saved D38 correctness evidence only; no models, tensors or audio read."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[3]
audit=json.loads((root/'results/infrastructure/d38-input-and-legacy-replay-audit.json').read_text())
national=json.loads((root/'results/fusion/d38-national-refit-verification.json').read_text())
regional=json.loads((root/'results/fusion/d38-regional-refit-verification.json').read_text())
rows=audit['components'];out=Path(__file__).resolve().parent
fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
names=['XLS-R','WavLM','Whisper','Qwen'];x=np.arange(4);floor=1e-9
for offset,key,label,color in ((-.18,'raw_training_tensor_difference','Training tensor drift','#648295'),(.18,'raw_evaluation_tensor_difference','Dev tensor drift','#d85b31')):
 values=[r[key]['maximum'] for r in rows]
 axes[0].bar(x+offset,[max(v,floor) for v in values],width=.36,label=label,color=color)
 for i,v in enumerate(values):
  axes[0].text(i+offset,max(v,floor)*1.3,'0' if not v else f'{v:.1e}',ha='center',fontsize=8)
axes[0].set(xticks=x,xticklabels=names,yscale='log',ylim=(floor,1e-4),ylabel='Maximum absolute raw feature difference',title='Legacy versus current cached vectors')
axes[0].legend(fontsize=8)
values=[national['maximum_absolute_probability_difference'],audit['identical_legacy_tensor_replay']['probability_difference_from_recorded_vote']['maximum'],regional['maximum_absolute_probability_difference']]
labels=['National current\ninputs vs prior vote','National identical\nlegacy-input replay','Regional identical\ncurrent cached inputs']
axes[1].bar(range(3),values,color=['#c44835','#4d9279','#4d9279'])
for i,v in enumerate(values):axes[1].text(i,v*1.4,f'{v:.2e}',ha='center',fontsize=9)
axes[1].axhline(1e-5,color='black',linestyle='--',label='Prespecified probability tolerance 1e-5')
axes[1].set(xticks=range(3),xticklabels=labels,yscale='log',ylim=(1e-9,.05),ylabel='Maximum absolute probability difference',title='Strict numerical reproduction; no threshold relaxation')
axes[1].legend(fontsize=8)
fig.suptitle('D38 audit: preserve the initial mismatch; identical-input cases reproduce the fixed vote',fontsize=12)
for extension in ('png','svg'):fig.savefig(out/f'comparison.{extension}',dpi=180,bbox_inches='tight')
plt.close(fig)
