# Resultados reais dos 27 treinamentos

Execução local no PC do autor, Ubuntu no WSL2, somente CPU. Fonte de dados: UCC 5Gdataset, sessões de download.

Melhor condição por MAE médio de validação: **L2 0,0001** (`regularization_l2`).

| Condição | MAE médio (Mbps) | DP entre sementes | RMSE médio (Mbps) | Fit médio (s) |
|---|---:|---:|---:|---:|
| L2 0,0001 | 48.6807 | 4.1567 | 71.4015 | 1.88 |
| Referência | 48.9746 | 4.6613 | 71.5599 | 1.78 |
| Dropout 0,2 | 49.1753 | 3.5460 | 71.7630 | 2.42 |
| Cosseno | 49.3413 | 3.5924 | 72.0869 | 1.71 |
| Momentum 0,9 | 49.6668 | 0.1871 | 72.2422 | 1.61 |
| Adam | 50.1821 | 3.1130 | 74.3523 | 2.06 |
| Exponencial | 50.2180 | 2.7822 | 73.8114 | 1.66 |
| He | 51.4013 | 2.5510 | 74.6437 | 1.85 |
| LR 0,0001 | 56.0742 | 2.6372 | 81.6017 | 2.74 |

Partições: 904 exemplos de treino, 228 de validação e 329 de teste, em 14/3/4 sessões. Sementes: 42, 123 e 2026. A arquitetura tem 80 entradas, 64 e 32 unidades ReLU e saída linear (7.297 parâmetros).

## Configuração selecionada

```json
{
  "initializer": "glorot",
  "learning_rate": 0.001,
  "schedule": "constant",
  "optimizer": "rmsprop",
  "momentum": 0.0,
  "dropout": 0.0,
  "l2": 0.0001
}
```

## Teste final

A condição foi escolhida na validação. A semente final **42** foi fixada antes do teste.

| Modelo | MAE (Mbps) | RMSE (Mbps) | R² |
|---|---:|---:|---:|
| MLP selecionada | 31.9024 | 50.7775 | 0.5714 |
| Persistência | 15.3484 | 37.3095 | 0.7686 |

Redução relativa de MAE frente à persistência: **-107.85%** (valor negativo indica piora).

Tempo acumulado de model.fit nas 27 redes: 53.11 s. Inclui validação e tracing, exclui construção, preparação e exportação. CPU: Intel(R) Core(TM) Ultra 7 155H.

## Interpretação

A condição selecionada é a melhor entre as nove configurações medidas, pelo critério previamente definido. A redução média de MAE frente à referência neural foi de apenas 0,60%, menor que a dispersão entre sementes. Não realizamos um teste de significância e não afirmamos superioridade estatística da L2. As ablações não demonstram independência dos fatores nem um ótimo global. Não fizemos uma busca adicional após consultar o teste.

A MLP não superou a persistência no MAE de teste neste recorte. A melhor condição neural da validação não garante superioridade sobre uma referência temporal simples.

Três sementes estimam a variabilidade do ajuste nas mesmas partições. O teste final usa uma realização e não fornece intervalo de confiança entre sementes. Uma operadora, um aparelho e sessões que podem compartilhar dias ou rotas restringem a validade externa. Throughput observado da aplicação não equivale à capacidade máxima do enlace.

## Artefatos e auditoria

`audit.json` verifica as 27 combinações distintas, métricas recalculadas das predições, seleção, semente final, hashes dos modelos, históricos, fontes e dados preparados. Os modelos completos ficam no diretório local de execução, fora do Git. Os CSVs, JSONs, configuração, ambiente e gráficos estão neste diretório publicado.

![MAE de validação](figures/validation_ranking.png)

![Curvas](figures/learning_curves.png)

![Teste](figures/test_sequence.png)

As curvas mostram o MAE retornado por fit antes de truncar previsões negativas. O ranking e as métricas finais usam inferência com previsões truncadas em zero. Por isso, o menor ponto de val_mae da curva pode diferir do MAE registrado no ranking, mesmo na mesma semente.
