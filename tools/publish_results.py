"""Publish audited, small scientific artifacts; exclude model weights and raw data."""
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = {'baseline':'Baseline', 'init_he':'He', 'lr_small':'LR 0.0001',
          'schedule_exp':'Exponential', 'schedule_cosine':'Cosine', 'momentum_09':'Momentum 0.9',
          'optimizer_adam':'Adam', 'regularization_dropout':'Dropout 0.2', 'regularization_l2':'L2 0.0001'}
root = Path(sys.argv[1])
prepared = Path(sys.argv[2])
destination = Path(sys.argv[3])
assert json.loads((root/'audit.json').read_text())['status'] == 'passed'
destination.mkdir(parents=True, exist_ok=False)
for source in root.rglob('*'):
    if source.is_file() and source.suffix in {'.json','.csv','.txt'}:
        target = destination/source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source,target)
for name in ['metadata.json','windows.csv']:
    shutil.copy2(prepared/name,destination/name)
figures = destination/'figures'; figures.mkdir()
ranking = pd.read_csv(root/'ranking.csv')
rows = pd.read_csv(root/'validation.csv')
selection = json.loads((root/'selection.json').read_text())
test = json.loads((root/'test.json').read_text())
execution = json.loads((root/'execution.json').read_text())
winner, seed = selection['condition'], selection['seed']
plan = json.loads((root/'plan.json').read_text())
condition = dict(plan['baseline'], **next({k:v for k,v in item.items() if k!='id'} for item in plan['conditions'] if item['id']==winner))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(10,5))
ax.barh([LABELS[v] for v in ranking.condition],ranking.mae_mean,xerr=ranking.mae_std,capsize=3,color='#005ca1')
ax.invert_yaxis();ax.set_xlabel('Validation MAE (Mbps), mean and sample SD across 3 seeds')
fig.tight_layout();fig.savefig(figures/'validation_ranking.png',dpi=200);plt.close(fig)
curves={}
for name in dict.fromkeys(['baseline',winner]):
    h=pd.read_csv(root/f'{name}_seed{seed}/history.csv')
    curves[name]={'epoch':list(range(1,len(h)+1)), 'train_mae_mbps':(h.mae*selection['std']).tolist(),
                  'validation_mae_mbps':(h.val_mae*selection['std']).tolist()}
fig,ax=plt.subplots(figsize=(10,5))
for name,c in curves.items():
    line,=ax.plot(c['epoch'],c['validation_mae_mbps'],label=LABELS[name]+' validation')
    ax.plot(c['epoch'],c['train_mae_mbps'],label=LABELS[name]+' training',linestyle='--',color=line.get_color())
ax.set_xlabel('Epoch');ax.set_ylabel('MAE (Mbps)');ax.legend();fig.tight_layout();fig.savefig(figures/'learning_curves.png',dpi=200);plt.close(fig)
p=pd.read_csv(root/'test_predictions.csv')
fig,ax=plt.subplots(figsize=(6,6))
ax.scatter(p.actual_mbps,p.predicted_mbps,s=12,alpha=.65,color='#005ca1')
lim=max(p.actual_mbps.max(),p.predicted_mbps.max());ax.plot([0,lim],[0,lim],color='#555555',linestyle='--')
ax.set_xlabel('Observed (Mbps)');ax.set_ylabel('MLP prediction (Mbps)');fig.tight_layout();fig.savefig(figures/'test_scatter.png',dpi=200);plt.close(fig)
manifest=pd.read_csv(prepared/'windows.csv');manifest=manifest[manifest.split=='test'].reset_index(drop=True)
assert len(manifest)==len(p)
times=pd.to_datetime(manifest.target_time)
groups=(manifest.session.ne(manifest.session.shift())|times.diff().ne(pd.Timedelta(seconds=1))).cumsum()
longest=groups.value_counts().idxmax();indices=manifest.index[groups.eq(longest)].tolist()[:40]
example=p.iloc[indices].to_dict('list')
example.update(session=manifest.loc[indices[0],'session'],timestamps=manifest.loc[indices,'target_time'].tolist())
fig,ax=plt.subplots(figsize=(10,4))
for column,label in [('actual_mbps','Observed'),('predicted_mbps','MLP'),('persistence_mbps','Persistence')]:
    ax.plot(range(len(indices)),p.loc[indices,column],label=label)
ax.set_xlabel('Elapsed time within the segment (s)');ax.set_ylabel('Throughput (Mbps)');ax.legend();fig.tight_layout();fig.savefig(figures/'test_sequence.png',dpi=200);plt.close(fig)
gain=100*(test['persistence']['mae_mbps']-test['mlp']['mae_mbps'])/test['persistence']['mae_mbps']
baseline=ranking.loc[ranking.condition.eq('baseline'),'mae_mean'].iloc[0]
validation_gain=(baseline-ranking.loc[ranking.condition.eq(winner),'mae_mean'].iloc[0])/baseline*100
effect=ranking.assign(validation_improvement_percent=(baseline-ranking.mae_mean)/baseline*100)
effect.to_csv(destination/'effects.csv',index=False)
summary={'winner':winner,'winner_label':LABELS[winner],'condition':condition,'selection':selection,'test':test,
         'ranking':ranking.to_dict('records'),'runs':rows.to_dict('records'),'curves':curves,'test_example':example,
         'test_predictions':p.to_dict('list'),'mae_gain_percent_vs_persistence':gain,
         'total_fit_seconds':float(rows.fit_seconds.sum()),'execution':execution,'labels':LABELS}
(destination/'presentation_data.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
lines=['# Results from 27 training runs','',
       'Local CPU-only execution on Ubuntu/WSL2. Data source: UCC 5Gdataset file-download sessions.', '',
       f"Best condition by mean validation MAE: **{LABELS[winner]}** (`{winner}`).",'',
       '| Condition | Mean MAE (Mbps) | Sample SD across seeds | Mean RMSE (Mbps) | Mean fit (s) |',
       '|---|---:|---:|---:|---:|']
for r in ranking.to_dict('records'):
    lines.append(f"| {LABELS[r['condition']]} | {r['mae_mean']:.4f} | {r['mae_std']:.4f} | {r['rmse_mean']:.4f} | {r['fit_seconds_mean']:.2f} |")
lines += ['',f"Partitions: 904 training, 228 validation, and 329 test examples across 14/3/4 sessions. Seeds: 42, 123, and 2026. The architecture has 80 inputs, hidden layers of 64 and 32 ReLU units, and a linear output (7,297 parameters).",'',
          '## Selected configuration','', '```json',json.dumps(condition,indent=2),'```','',
          '## Final test','',f"The condition was selected on validation data. Final seed **{seed}** was fixed before testing.", '',
          '| Model | MAE (Mbps) | RMSE (Mbps) | R² |','|---|---:|---:|---:|']
for name,key in [('Selected MLP','mlp'),('Persistence','persistence')]:
    m=test[key];lines.append(f"| {name} | {m['mae_mbps']:.4f} | {m['rmse_mbps']:.4f} | {m['r2']:.4f} |")
lines += ['',f"Relative MAE reduction against persistence: **{gain:.2f}%** (a negative value indicates worse performance).",'',
          f"Accumulated model.fit time across 27 networks: {rows.fit_seconds.sum():.2f} s. Includes validation and tracing; excludes construction, preparation, and export. CPU: {execution['cpu']}.", '',
          '## Interpretation','',
          f'The selected condition is the best of the nine measured configurations under the predefined criterion. Its mean validation MAE improvement over the neural baseline was {validation_gain:.2f}%. Compare this difference with the dispersion across seeds. No significance test was performed, and statistical superiority of L2 is not claimed. Ablations do not establish factor independence or a global optimum. No additional search was performed after inspecting the test set.', '',
          ('The MLP reduced test MAE relative to persistence in this dataset split.' if gain>0 else 'The MLP did not outperform persistence in test MAE on this dataset split. The best neural condition on validation data does not guarantee superiority over a simple temporal baseline.'), '',
          'Three seeds estimate fitting variability on the same partitions. The final test uses one realization and provides no confidence interval across seeds. One operator, one handset, and sessions that may share days or routes limit external validity. Observed application throughput is not maximum link capacity.', '',
          '## Artifacts and audit','',
          '`audit.json` records checks of all 27 distinct pairs, metrics recomputed from predictions, selection, the final seed, model hashes, histories, source files, and prepared data. Complete models remain in the local run directory, outside Git. CSVs, JSONs, configuration, environment information, and figures are included in this published directory.', '',
          '![Validation MAE](figures/validation_ranking.png)', '', '![Learning curves](figures/learning_curves.png)', '', '![Test predictions](figures/test_sequence.png)']
lines += ['', 'Learning curves show MAE returned by fit before clipping negative predictions, converted to Mbps. Ranking and final metrics use inference with predictions clipped at zero. The curve minimum can therefore differ from the recorded ranking MAE, even for the same seed.']
(destination/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'winner':winner,'test':test,'mae_gain_percent':gain,'destination':str(destination)},indent=2))
