# Previsão de throughput em redes 5G

Como inicialização, learning rate, escalonamento, momentum, otimizadores e
regularização afetam uma rede neural que prevê o throughput de download?

Projeto de uma disciplina introdutória de redes neurais, com aplicação em
redes móveis. A rede recebe as dez últimas medições e prevê o throughput da
aplicação um segundo à frente. A previsão é emitida quando a última medição
indica conexão 5G e download ativo. O alvo pode incluir uma queda posterior
para outra tecnologia: não usamos informação futura para escolher as entradas.

[Repositório GitHub](https://github.com/rafaelsilvabr/5g-throughput-lab)

**Resultados:** os 27 treinamentos foram executados no PC do autor, em CPU no Ubuntu/WSL2, em 11/12/2026. A condição com L2 de 0,0001 teve o menor MAE médio de validação (48,68 ± 4,16 Mbps). No teste, a MLP teve MAE de 31,90 Mbps e a persistência, 15,35 Mbps. A referência temporal simples foi melhor neste recorte. Consulte o [relatório e os artefatos auditados](results/published/local_wsl_20261211/REPORT.md).

## Comece aqui

Use Python 3.11 ou 3.12. GPU é opcional. No PowerShell, a partir desta pasta:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
throughput5g download
throughput5g prepare
throughput5g train --config configs/smoke.json --output results/runs/smoke-01
```

Linux/macOS: substitua a ativação por `source .venv/bin/activate`. No Windows, o [guia de WSL](docs/wsl.md) descreve o ambiente local validado.
Também é possível usar `python -m throughput5g.cli` no lugar de `throughput5g`.
O smoke verifica a execução com duas épocas; não serve para escolher a melhor configuração.

Para os experimentos da disciplina:

```powershell
throughput5g train --config configs/experiments.json --output results/runs/experiments-01
```

Serão treinadas **9 condições × 3 sementes = 27 redes**. Examine
`validation.csv`, `ranking.csv` e os históricos. Se criar uma combinação
dos melhores ajustes, adicione-a a uma cópia do JSON e repita a comparação
na validação antes de encerrar a seleção. Interações podem inverter os ganhos
observados nas ablações. Não é uma busca exaustiva nem uma garantia de ótimo global.

Somente depois de encerrar as escolhas, execute a avaliação final:

```powershell
throughput5g evaluate --run results/runs/experiments-01
```

O comando avalia a condição com menor MAE médio de validação, usando a primeira
semente previamente fixada no plano. Não escolhe a semente pelo teste. Compara
o modelo com persistência: a próxima taxa será igual à última observação.
O teste não é aberto pelo treinamento, e a avaliação recusa sobrescrever `test.json`.

## Experimentos

| Condição | Mudança em relação à referência |
|---|---|
| `baseline` | Glorot, RMSprop sem momentum, LR 0,001 constante, sem regularização |
| `init_he` | Inicialização He nas camadas ocultas |
| `lr_small` | LR inicial 0,0001 |
| `schedule_exp` | Decaimento exponencial até 10% da taxa inicial no orçamento máximo |
| `schedule_cosine` | Decaimento cosseno até 10% da taxa inicial no orçamento máximo |
| `momentum_09` | Momentum 0,9 no RMSprop |
| `optimizer_adam` | Adam com momentos padrão |
| `regularization_dropout` | Dropout 0,2 após cada camada oculta |
| `regularization_l2` | Penalização L2 de 0,0001 nas camadas ocultas |

O momentum é do otimizador RMSprop; não se trata de Batch Normalization.
A arquitetura é uma MLP de 64 e 32 neurônios ReLU, com uma saída linear.
As entradas são padronizadas, o alvo é escalado com estatísticas do treino
e as métricas são convertidas de volta para Mbps. Previsões negativas são
truncadas em zero na comparação de validação e de teste.

## Dados e validade

Fonte: [UCC — Beyond Throughput, The Next Generation](https://github.com/uccmisl/5Gdataset),
publicado por Raca et al. no ACM MMSys 2020. Usamos somente as sessões de
download de arquivo do ZIP público, sem as simulações ns-3 e sem streaming.
O download verifica um SHA-256 fixado; não extrai arquivos arbitrários do ZIP.

As entradas são throughput anterior, RSRP, RSRQ, SNR, CQI, velocidade,
indicadores de 5G e download ativo. A fonte armazena throughput em kbps;
o código converte para Mbps. Esses indicadores são os registrados pelo
aplicativo: não assumimos que todos sejam medições nativas do enlace NR.

Sessões inteiras são separadas em aproximadamente 70%/15%/15%. Janelas não
cruzam sessões, segundos ausentes ou fronteiras de partição. A divisão usa
semente 42, independente das sementes de treinamento. Imputação e normalização
são ajustadas apenas no treino. Consulte o [protocolo](docs/protocol.md).

Os dados vêm de uma operadora e de uma coleta histórica. Separar sessões não
garante rotas ou dias independentes; o desempenho não representa toda rede 5G.
Throughput observado da aplicação não equivale à capacidade máxima do canal.

## Estrutura

```text
configs/                   Planos da busca e execução rápida
src/throughput5g/data.py    Download, limpeza, divisão e janelas
src/throughput5g/model.py   MLP, inicializadores e otimizadores
src/throughput5g/experiment.py  Treinamento, seleção e teste final
src/throughput5g/cli.py     Comandos de execução
tests/                     Causalidade, separação e cobertura dos fatores
docs/                      Protocolo e validação técnica
data/raw/                  ZIP original, fora do Git
data/processed/            Janelas, manifesto e estatísticas, fora do Git
results/runs/              Resultados e modelos, fora do Git
```

Consulte a [validação e auditoria](docs/validation.md) e as [atribuições](THIRD_PARTY.md). Código autoral sob [MIT](LICENSE);
o dataset segue os termos da fonte e não está incluído neste repositório.
