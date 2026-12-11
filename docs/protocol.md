# Protocolo experimental

## Pergunta, alvo e hipóteses

Prever o throughput da aplicação um segundo à frente durante sessões de
download, usando somente observações disponíveis até o instante atual.
Hipóteses: He pode melhorar a otimização com ReLU; escalonamento pode estabilizar
o ajuste; regularização pode reduzir sobreajuste. Todas dependem de evidência.
Primeiro verificar se a MLP supera persistência. Uma rede que não a supera
também gera uma conclusão válida para a disciplina.

## Preparação e separação

1. Conferir o SHA-256 do ZIP original.
2. Ler CSVs em `Download`, mantendo a sessão como identificador de grupo.
3. Ordenar por timestamp e manter o último registro de segundos duplicados.
4. Converter placeholders para ausentes; descartar throughput negativo e CQI
   fora de 0–15; marcar RSRP inferior a −150 dBm como ausente.
5. Separar sessões completas com semente fixa, antes de criar as janelas.
6. Exigir dez observações históricas consecutivas e alvo no segundo seguinte.
7. Emitir previsões quando a última entrada indicar 5G e estado D. O modo e o
   estado do alvo não são critérios de inclusão. Assim, não eliminamos fallbacks futuros.
8. Ajustar medianas e padronização por posição da janela apenas no treino.
   Uma coluna inteira ausente usa o tratamento de coluna vazia do SimpleImputer
   (`keep_empty_features=True`). Não interpolar usando o futuro.

`metadata.json` registra a origem, os grupos, as contagens e o pré-processamento.
`windows.csv` permite localizar cada previsão na sessão e nos instantes originais.
A semente da divisão não varia entre condições nem entre repetições.

## Treinamento e seleção

Mesmas partições, arquitetura, lote e limite de épocas para todas as condições.
O plano completo usa até 60 épocas e paciência 8. Early stopping restaura o
menor MAE de validação, sem incluir a penalização L2 nessa métrica. MSE é a
função de ajuste; a regularização entra adicionalmente no objetivo do modelo.
Glorot/He variam apenas nas camadas ocultas; a saída mantém Glorot.

Escalonadores são atualizados por minibatch. O orçamento máximo define sua
duração; early stopping pode encerrar antes do fim do decaimento. No Adam,
o parâmetro momentum do RMSprop não se aplica; seus momentos ficam nos padrões
da biblioteca, de acordo com a configuração registrada.

Métrica principal: MAE em Mbps, média sobre as sementes 42, 123 e 2026.
Métricas auxiliares: RMSE, R², dispersão entre sementes e tempo de `fit`
(inclui validação e tracing; exclui preparação, construção e exportação).
Uma única execução tem dispersão indefinida, não zero.

Comparações são ablações a partir de uma referência comum. Não interpretar
efeitos isolados como independentes nem somar melhorias automaticamente.
Uma combinação posterior deve ser medida novamente na validação. Para isso,
copiar o plano, acrescentar a condição e executar em um diretório novo. O
pipeline recusa reutilizar diretórios de execução para evitar mistura de dados.

## Teste final

O treinamento lê apenas treino e validação; registra hashes dos dados preparados
para verificar que a avaliação usa os mesmos arquivos. O comando `evaluate`
abre o teste somente após a seleção estar concluída. Usa o modelo da primeira
semente do plano, sem selecionar uma realização favorável. Isso fornece um
resultado final de uma realização, não média e incerteza de teste sobre sementes.

Compare MAE/RMSE/R² da MLP e da persistência nos mesmos exemplos. Preserve
`test.json`, predições, modelo, fontes e ambiente. Não adaptar hiperparâmetros
com base no teste. Um estudo posterior que o reutilize deve ser identificado
como exploratório. Não executar avaliação de teste no smoke.

## Limitações e extensões

Uma rede, operadora, aparelho e contexto histórico restringem a validade externa.
Sessões distintas podem compartilhar dia e rota. Os períodos consecutivos são
correlacionados; três sementes medem variabilidade do treino, não independência
das observações. Métricas agregadas podem esconder erros em quedas bruscas.

Extensões: divisão por dia/rota, erro por sessão e tecnologia futura, comparação
com regressão linear/Ridge, múltiplos horizontes e rede recorrente. Essas
extensões não são necessárias para cobrir os seis fatores da disciplina.

## Referências

- Raca, D.; Leahy, D.; Sreenan, C. J.; Quinlan, J. J. (2020).
  *Beyond Throughput, The Next Generation: A 5G Dataset with Channel and Context Metrics*.
  [DOI: 10.1145/3339825.3394938](https://doi.org/10.1145/3339825.3394938).
- [TensorFlow — RMSprop](https://www.tensorflow.org/api_docs/python/tf/keras/optimizers/RMSprop).
- [TensorFlow — CosineDecay](https://www.tensorflow.org/api_docs/python/tf/keras/optimizers/schedules/CosineDecay).
