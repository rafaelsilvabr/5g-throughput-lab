# Plano de entrega

## Antes dos experimentos

- Instalar o ambiente e executar os testes.
- Baixar o ZIP auditado e preparar os dados.
- Conferir contagens e sessões em `metadata.json` e os instantes de `windows.csv`.
- Executar o smoke sem consultar o teste final.

## Experimentos da disciplina

- Executar as nove condições com as três sementes.
- Examinar ranking, custo e curvas de loss/MAE nos CSVs de histórico.
- Preparar gráficos de MAE médio e dispersão, além das curvas de aprendizagem.
- Se necessário, medir uma combinação adicional dos ajustes promissores.
- Encerrar a seleção pela validação e só então executar `evaluate`.
- Produzir gráfico observado × previsto e comparar com persistência no teste.
- Registrar uma conclusão compatível com as limitações, mesmo se a referência vencer.

## Código e vídeo

- Publicar fontes, plano de configuração e pequenos artefatos dos resultados.
- Manter dados brutos, ambientes e modelos pesados fora do Git.
- Para a entrega, copiar explicitamente JSONs/CSVs e gráficos selecionados para
  `results/published/`, além do plano e ambiente correspondentes. Revisar antes do commit.
- Gravar o roteiro de 28 minutos, conferindo o limite de 30 minutos no arquivo final.
- Informar no README os links do vídeo, os resultados e o commit utilizado.

## Estado inicial

A estrutura, os comandos e o protocolo estão implementados. A execução completa,
os gráficos da entrega, a conclusão e a gravação do vídeo permanecem como etapas
do trabalho experimental. Não preencher resultados com números sintéticos.
