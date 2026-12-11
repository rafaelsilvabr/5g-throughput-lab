# Executar localmente no WSL

O experimento publicado rodou em Ubuntu no WSL2, no PC do autor, com CPU.
Python 3.11 ou 3.12 é necessário para as versões fixadas. O Python 3.14 do
Ubuntu instalado neste PC não atende à faixa declarada pelo projeto.

Após instalar o [uv pela fonte oficial](https://docs.astral.sh/uv/getting-started/installation/),
abra o Ubuntu e entre no diretório do projeto. Crie um ambiente Linux separado:

```bash
uv venv --python 3.12 "$HOME/.local/share/5g-throughput-lab/venv"
source "$HOME/.local/share/5g-throughput-lab/venv/bin/activate"
uv pip install -e '.[dev]'
```

Para usar as mesmas versões transitivas do experimento, instale a lista
reproduzível a partir da raiz do repositório:

```bash
uv pip install -r results/published/local_wsl_20261211/requirements-reproduce.txt
```

Configure o mesmo perfil de CPU antes de importar TensorFlow:

```bash
export TF_NUM_INTRAOP_THREADS=4
export TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=4
export TF_ENABLE_ONEDNN_OPTS=0
export CUDA_VISIBLE_DEVICES=-1
python -m pytest -q
throughput5g download
throughput5g prepare
throughput5g train --config configs/experiments.json --output results/runs/minha_execucao
throughput5g evaluate --run results/runs/minha_execucao
python tools/audit_results.py results/runs/minha_execucao data/processed/main
python tools/publish_results.py results/runs/minha_execucao data/processed/main results/published/minha_execucao
```

Se os dados já estiverem preparados, mantenha a partição existente e omita
`prepare`. Para uma preparação nova, use `--output` em um diretório vazio e
informe esse mesmo caminho com `--data` nos comandos de treinamento e avaliação.
Diretórios de execução e publicação precisam ser novos. A avaliação recusa
sobrescrever o teste final.

Modelos, dados brutos e ambientes permanecem fora do Git. As diferenças de CPU,
versões e bibliotecas podem alterar resultados numéricos e tempos. As sementes
e o determinismo reduzem a variação sem prometer igualdade entre plataformas.
