"""Render committed aggregate D31/D27 development comparison; no model/audio I/O."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
report=json.loads((root/'results/infrastructure/ecapa-comparison.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(10.5,5.2),sharey=True)
for axis,row in zip(axes,report['rows']):
 values=[row['D27_macro_f1'],row['D31_macro_f1']]
 axis.bar(['D27: frozen fusion','D31: ECAPA probe'],values,color=['#2166AC','#B35806'],width=.6)
 for x,value in enumerate(values):axis.text(x,value+.025,f'{value:.3f}',ha='center',weight='bold')
 title='Five regional categories (exploratory)' if row['cohort']=='regional' else 'Two national varieties (primary)'
 axis.set(title=title,ylim=(0,1.05),xlabel=f"{row['dev_clips']} dev clips / {row['dev_groups']} contributor groups")
 axis.yaxis.grid(alpha=.2);axis.set_axisbelow(True)
axes[0].set_ylabel('Speaker-balanced macro-F1')
fig.suptitle('ECAPA did not improve either development comparison',fontsize=15,weight='bold',y=.98)
fig.text(.5,.025,'Single seed42, first10s, identical within-cohort train/dev rows • Point estimates only; no bootstrap intervals\nRelated CV17 cohorts; different label resolutions. Speaker-discriminative pretraining does not establish dialect accuracy.',ha='center',va='bottom',fontsize=9.5)
fig.tight_layout(rect=(0,.14,1,.9))
for ext in ('png','svg'):
 path=root/f'results/figures/ecapa-development.{ext}';path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=180,bbox_inches='tight')
 if ext=='svg':path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
plt.close(fig)
