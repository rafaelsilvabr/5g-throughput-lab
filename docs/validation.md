# Validação inicial

- Seis testes do protocolo passaram em Python 3.12: causalidade das janelas,
  isolamento de sessões, tratamento de lacunas, manutenção de fallbacks futuros,
  métricas e cobertura dos fatores no plano experimental.
- O ZIP público foi baixado e seu SHA-256 foi fixado no código.
- A preparação real encontrou 21 sessões de download, separadas em 14/3/4.
  Com histórico de dez medições consecutivas, download ativo e conexão atual 5G,
  foram obtidas 904/228/329 janelas de treino/validação/teste.
- A disponibilidade do TensorFlow foi verificada, mas a importação do Keras
  no ambiente Windows existente falhou porque uma política de Controle de
  Aplicativo bloqueou uma DLL do h5py. O teste fora do sandbox teve o mesmo
  resultado. Não foi alterada a política do sistema.

O teste de integração `tests/test_training.py` verifica as nove condições,
serialização, separação da avaliação e proteção contra sobrescrita. Usa dados
artificiais e está incluído no CI Linux. Seus dados não são resultados do projeto.
O resultado do CI deve ser consultado no GitHub; não confundir teste automatizado
com a execução científica das 27 redes.

O treinamento real, o smoke real e a avaliação final ainda não foram executados.
Para validar localmente somente o protocolo, sem importar Keras:

```powershell
python -m pytest tests/test_protocol.py -q
```

Para verificar tudo em ambiente funcional:

```powershell
python -m pytest -q
```
