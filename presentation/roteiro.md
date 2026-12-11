# Roteiro do vídeo — previsão de throughput 5G

Exposição planejada: **28 minutos**, com dois minutos de margem para o limite.
Gráficos e valores deverão vir das execuções concluídas; este roteiro não
antecipa qual configuração vencerá. Ensaiar com cronômetro.

| Tempo | Conteúdo e apoio visual |
|---|---|
| 0–3 min | Problema: a taxa varia; exemplo de previsão um segundo à frente; throughput da aplicação versus capacidade do enlace. |
| 3–7 min | Origem dos dados, unidade Mbps, sessões de download, indicadores de rádio e presença de 4G/5G. Mostrar uma série real. |
| 7–10 min | Janela histórica → MLP → próxima medição. Explicar 64/32 neurônios, ReLU, saída linear e referência de persistência. |
| 10–14 min | Separação por sessão, causalidade, imputação no treino e seleção pela validação. Mostrar um exemplo de vazamento evitado. |
| 14–21 min | Tabela das nove condições e resultados de validação com média/dispersão. Relacionar cada comparação a um fator exigido. Mostrar curvas e tempo. |
| 21–25 min | Modelo selecionado, avaliação final e comparação com persistência; exemplos de erros, especialmente quedas bruscas. |
| 25–28 min | Melhor combinação entre as medidas, limitações, como reproduzir pelo README e link do GitHub. |

## Perguntas que a apresentação deve responder

1. O que está disponível no instante da previsão? O que ainda não está?
2. Por que não misturar janelas de uma mesma sessão entre treino e teste?
3. O que mudou em cada comparação? O que ficou igual?
4. Quanto melhorou o MAE em relação à referência, e com qual custo?
5. A melhoria se mantém entre sementes? Quais conclusões os dados não permitem?

Preparar os gráficos antes de gravar. Demonstrar os comandos e seus artefatos
sem aguardar o treinamento completo durante o vídeo.
