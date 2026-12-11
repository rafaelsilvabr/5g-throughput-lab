# Validação e execução científica

Em 11/12/2026, os **27 treinamentos reais** e a avaliação final foram executados
no PC do autor, em Ubuntu no WSL2, somente CPU Intel Core Ultra 7 155H.
O ambiente usa Python 3.12.16, TensorFlow 2.20.0 e Keras 3.11.3.

## Testes e dados

Os sete testes passaram localmente antes dos treinamentos. Os seis testes de
protocolo verificam causalidade das janelas, isolamento de sessões, tratamento
de lacunas, manutenção de fallbacks futuros, métricas e cobertura dos fatores.
O teste de integração verifica as nove condições, serialização e separação do
teste, usando dados artificiais apenas como fixture de software.

Os treinamentos científicos usam os dados reais da UCC: 21 sessões de download,
divididas em 14/3/4 sessões e 904/228/329 janelas de treino/validação/teste.
O SHA-256 do ZIP original, o manifesto e as estatísticas estão arquivados com
os [resultados publicados](../results/published/local_wsl_20261211/REPORT.md).

## Auditoria dos resultados

`tools/audit_results.py` recalcula as métricas a partir das predições e verifica:

- As 27 combinações distintas de condição e semente.
- Métricas individuais, melhor época e hashes dos 27 modelos.
- Seleção por MAE médio de validação e semente final pré-fixada em 42.
- Hashes dos fontes e dos dados preparados.
- Métricas finais da MLP e da persistência nos mesmos 329 exemplos.

A auditoria passou. Seu recibo está em
[`audit.json`](../results/published/local_wsl_20261211/audit.json).
As versões completas estão em `requirements-lock-wsl.txt`. O arquivo
`requirements-reproduce.txt` substitui apenas o caminho editável local por `-e .`.

## Reprodução

```bash
python -m pytest -q
python tools/audit_results.py results/runs/minha_execucao data/processed/main
```

A auditoria exige uma busca completa de 27 execuções e avaliação final concluída.
Consulte o [guia de WSL](wsl.md) para preparar o ambiente no Windows.

A política de Controle de Aplicativo do Windows nativo bloqueou uma DLL do h5py
no ambiente anteriormente disponível. A execução científica em WSL não alterou
essa política. Os resultados reportados são locais, sem runner remoto de treinamento.
