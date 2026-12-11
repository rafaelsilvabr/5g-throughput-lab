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

LABELS = {'baseline':'Referência', 'init_he':'He', 'lr_small':'LR 0,0001',
          'schedule_exp':'Exponencial', 'schedule_cosine':'Cosseno', 'momentum_09':'Momentum 0,9',
          'optimizer_adam':'Adam', 'regularization_dropout':'Dropout 0,2', 'regularization_l2':'L2 0,0001'}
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
ax.invert_yaxis();ax.set_xlabel('MAE de validação (Mbps), média e desvio padrão de 3 sementes')
fig.tight_layout();fig.savefig(figures/'validation_ranking.png',dpi=200);plt.close(fig)
curves={}
for name in dict.fromkeys(['baseline',winner]):
    h=pd.read_csv(root/f'{name}_seed{seed}/history.csv')
    curves[name]={'epoch':list(range(1,len(h)+1)), 'train_mae_mbps':(h.mae*selection['std']).tolist(),
                  'validation_mae_mbps':(h.val_mae*selection['std']).tolist()}
fig,ax=plt.subplots(figsize=(10,5))
for name,c in curves.items():
    line,=ax.plot(c['epoch'],c['validation_mae_mbps'],label=LABELS[name]+' validação')
    ax.plot(c['epoch'],c['train_mae_mbps'],label=LABELS[name]+' treino',linestyle='--',color=line.get_color())
ax.set_xlabel('Época');ax.set_ylabel('MAE (Mbps)');ax.legend();fig.tight_layout();fig.savefig(figures/'learning_curves.png',dpi=200);plt.close(fig)
p=pd.read_csv(root/'test_predictions.csv')
fig,ax=plt.subplots(figsize=(6,6))
ax.scatter(p.actual_mbps,p.predicted_mbps,s=12,alpha=.65,color='#005ca1')
lim=max(p.actual_mbps.max(),p.predicted_mbps.max());ax.plot([0,lim],[0,lim],color='#555555',linestyle='--')
ax.set_xlabel('Observado (Mbps)');ax.set_ylabel('MLP prevista (Mbps)');fig.tight_layout();fig.savefig(figures/'test_scatter.png',dpi=200);plt.close(fig)
manifest=pd.read_csv(prepared/'windows.csv');manifest=manifest[manifest.split=='test'].reset_index(drop=True)
assert len(manifest)==len(p)
times=pd.to_datetime(manifest.target_time)
groups=(manifest.session.ne(manifest.session.shift())|times.diff().ne(pd.Timedelta(seconds=1))).cumsum()
longest=groups.value_counts().idxmax();indices=manifest.index[groups.eq(longest)].tolist()[:40]
example=p.iloc[indices].to_dict('list')
example.update(session=manifest.loc[indices[0],'session'],timestamps=manifest.loc[indices,'target_time'].tolist())
fig,ax=plt.subplots(figsize=(10,4))
for column,label in [('actual_mbps','Observado'),('predicted_mbps','MLP'),('persistence_mbps','Persistência')]:
    ax.plot(range(len(indices)),p.loc[indices,column],label=label)
ax.set_xlabel('Tempo decorrido no trecho (s)');ax.set_ylabel('Throughput (Mbps)');ax.legend();fig.tight_layout();fig.savefig(figures/'test_sequence.png',dpi=200);plt.close(fig)
gain=100*(test['persistence']['mae_mbps']-test['mlp']['mae_mbps'])/test['persistence']['mae_mbps']
baseline=ranking.loc[ranking.condition.eq('baseline'),'mae_mean'].iloc[0]
effect=ranking.assign(validation_improvement_percent=(baseline-ranking.mae_mean)/baseline*100)
effect.to_csv(destination/'effects.csv',index=False)
summary={'winner':winner,'winner_label':LABELS[winner],'condition':condition,'selection':selection,'test':test,
         'ranking':ranking.to_dict('records'),'runs':rows.to_dict('records'),'curves':curves,'test_example':example,
         'test_predictions':p.to_dict('list'),'mae_gain_percent_vs_persistence':gain,
         'total_fit_seconds':float(rows.fit_seconds.sum()),'execution':execution,'labels':LABELS}
(destination/'presentation_data.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
lines=['# Resultados reais dos 27 treinamentos','',
       'Execução local no PC do autor, Ubuntu no WSL2, somente CPU. Fonte de dados: UCC 5Gdataset, sessões de download.', '',
       f"Melhor condição por MAE médio de validação: **{LABELS[winner]}** (`{winner}`).",'',
       '| Condição | MAE médio (Mbps) | DP entre sementes | RMSE médio (Mbps) | Fit médio (s) |',
       '|---|---:|---:|---:|---:|']
for r in ranking.to_dict('records'):
    lines.append(f"| {LABELS[r['condition']]} | {r['mae_mean']:.4f} | {r['mae_std']:.4f} | {r['rmse_mean']:.4f} | {r['fit_seconds_mean']:.2f} |")
lines += ['',f"Partições: 904 exemplos de treino, 228 de validação e 329 de teste, em 14/3/4 sessões. Sementes: 42, 123 e 2026. A arquitetura tem 80 entradas, 64 e 32 unidades ReLU e saída linear (7.297 parâmetros).",'',
          '## Configuração selecionada','', '```json',json.dumps(condition,indent=2),'```','',
          '## Teste final','',f"A condição foi escolhida na validação. A semente final **{seed}** foi fixada antes do teste.", '',
          '| Modelo | MAE (Mbps) | RMSE (Mbps) | R² |','|---|---:|---:|---:|']
for name,key in [('MLP selecionada','mlp'),('Persistência','persistence')]:
    m=test[key];lines.append(f"| {name} | {m['mae_mbps']:.4f} | {m['rmse_mbps']:.4f} | {m['r2']:.4f} |")
lines += ['',f"Redução relativa de MAE frente à persistência: **{gain:.2f}%** (valor negativo indica piora).",'',
          f"Tempo acumulado de model.fit nas 27 redes: {rows.fit_seconds.sum():.2f} s. Inclui validação e tracing, exclui construção, preparação e exportação. CPU: {execution['cpu']}.", '',
          '## Interpretação','',
          'A condição selecionada é a melhor entre as nove configurações medidas, pelo critério previamente definido. As ablações não demonstram independência dos fatores nem um ótimo global. Não fizemos uma busca adicional após consultar o teste.', '',
          ('A MLP reduziu o MAE de teste frente à persistência neste recorte.' if gain>0 else 'A MLP não superou a persistência no MAE de teste neste recorte. A melhor condição neural da validação não garante superioridade sobre uma referência temporal simples.'), '',
          'Três sementes estimam a variabilidade do ajuste nas mesmas partições. O teste final usa uma realização e não fornece intervalo de confiança entre sementes. Uma operadora, um aparelho e sessões que podem compartilhar dias ou rotas restringem a validade externa. Throughput observado da aplicação não equivale à capacidade máxima do enlace.', '',
          '## Artefatos e auditoria','',
          '`audit.json` verifica as 27 combinações distintas, métricas recalculadas das predições, seleção, semente final, hashes dos modelos, históricos, fontes e dados preparados. Os modelos completos ficam no diretório local de execução, fora do Git. Os CSVs, JSONs, configuração, ambiente e gráficos estão neste diretório publicado.', '',
          '![MAE de validação](figures/validation_ranking.png)', '', '![Curvas](figures/learning_curves.png)', '', '![Teste](figures/test_sequence.png)']
(destination/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'winner':winner,'test':test,'mae_gain_percent':gain,'destination':str(destination)},indent=2))
