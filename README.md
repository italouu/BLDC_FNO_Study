# Neural operators para a densidade de fluxo de um motor BLDC

Predição da densidade de fluxo $\mathbf B = (B_r, B_\theta)$ na seção de um motor BLDC de rotor
externo (42 polos / 36 ranhuras, setor periódico de 120°) com correntes de fase. A entrada são
os mapas de material ($\mu_r$, polaridade $M$, densidade de corrente $J$) e a saída vem de neural
operators treinados contra a solução do FEMM (magnetostática não linear).

```
sorteio do design -> FEMM (A_z, P1) -> .ans.gz (raw) -> parse (B suavizado, polar) -> chunks
    -> treino (archs × mse/mae) -> pós-processamento (dados) -> figuras e tabelas do artigo
```

| Arch | Entrada | Saída | No artigo |
|---|---|---|---|
| `FNO2d` | grade polar 138×276 | $\mathbf B$ por célula | FNO2d |
| `FNO_GNN` | grade + grafo de vértices | $\mathbf B$ por nó (FNO interpolado + resíduo da GNN) | FNO_GNN |
| `FNO_BipartiteGNN` | grade + elementos (principal) + vértices (auxiliar) | $\mathbf B$ por elemento | FNO_Bipartite |
| `FNO_SplitGNN` | grade + grafo dual de elementos + vértices divididos por material | $\mathbf B$ por elemento e por vértice×material | FNO_SplitGNN |

## Dados e modelos treinados

Disponíveis em https://huggingface.co/datasets/italouu/BLDC_FNO_Study. Baixe e extraia os três arquivos dentro de `data/`:

| Arquivo | Conteúdo |
|---|---|
| `raw.zip` | 6000 soluções FEM (`.ans.gz`) e `valid_designs.csv` |
| `logs.zip` | runs treinadas das 4 archs (MSE e MAE): `best.pth`, configs e logs |
| `torque_sweep.zip` | 80 amostras de teste × 16 ângulos θe, para as curvas de torque |

Os hashes estão em `SHA256SUMS.txt`, no mesmo repositório.

Documentação técnica em `docs/claude/`:
- `dados.md`: problema físico, FEMM, gabaritos, layouts e datasets;
- `modelos.md`: archs, perda, treino e baterias;
- `avaliacao.md`: métricas, etapas de pós-processamento, e figuras e tabelas do artigo (§8).

## Requisitos

- Python 3.12 e GPU com CUDA para o treino e a inferência. O treino da bateria `split` tem pico
  de 31,9 GiB de memória alocada na GPU (`torch.cuda.max_memory_allocated`, o valor da
  `tab:hparams`), numa NVIDIA L40S de 48 GB. O `nvidia-smi` mostra mais (37–43 GB) porque inclui a
  memória reservada pelo alocador do PyTorch; rode com
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Windows + FEMM 4.2** (com `pyfemm` e `pywin32`) para gerar o raw, resolver as varreduras de
  torque (`torque batch --femm`), medir o custo (`timing`) e `saturation --check-femm`. O parse,
  o treino e o restante do pós-processamento rodam sem o FEMM.
- Fonte **Times New Roman** instalada para as figuras do artigo (o estilo falha sem ela, em vez
  de trocar de fonte).
- Disco: raw cerca de 7,5 GB (6000 amostras), chunks cerca de 240 GB (4 datasets), predições
  salvas cerca de 4,5 GB, varreduras de torque cerca de 1,6 GB.

## Instalação

```
python -m venv .venv
.venv\Scripts\activate                 # Windows
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Convenções

- Os scripts rodam da raiz do projeto: `python -m scripts.<nome>`.
- Imports com o prefixo `src.` (ex.: `from src.data_gen.parsers.ans_parsing import read_ans`).
- Registros: `ARCH_REGISTRY` (`src/neural_op/archs/__init__.py`), `LOSS_REGISTRY`
  (`src/neural_op/losses.py`: `mse`, `mae`), `LOSS_CFG_REGISTRY` (`src/configs/loss.py`). A arch e
  a loss de uma run vêm do tipo de `arch_cfg` e `loss_cfg`.
- Configs: `DatagenConfig` (`src/configs/datagen.py`); `NnCfg` e as configs de arch
  (`src/configs/training.py`); `MonitorCfg` (`src/configs/monitor.py`); baterias em
  `src/configs/batteries/` (`bldc`, `split`).
- Pastas de dados (fora do git, criadas pelo pipeline): raw `data/raw/BLDC_138x276/`; chunks
  `data/torch/data_chunks/BLDC_138x276/<arch>/`; runs `data/logs/BLDC_138x276/<arch>/run_XXXX/`
  e manifestos `data/logs/_batteries/<nome>/`; caches `data/temp/`; resultados
  `resultados/BLDC_138x276/dados/`. Os subsets de avaliação são os do `split.json` de cada run
  (`test`: 19 chunks, 608 amostras, nunca vistos no treino).

## Estrutura

```
scripts/
  generate_raw.py          raw: sorteio + FEMM -> data/raw/<dataset>/sample_*.ans.gz + valid_designs.csv
  build_datasets.py        3 datasets numa passada -> chunks (build_chunks_main/_bipartite: parciais)
  build_chunks_split.py    dataset do FNO_SplitGNN
  run_battery.py, train.py baterias (manifesto, hash, retomada) e treino avulso
  infer_chunks.py          predições salvas das runs nos chunks (data/temp/inference)
  postprocess.py           etapas de dados: eval, surface, regions, torque, saturation, timing, train-table
  run_postprocess.py       regions com memória controlada, checkpoint e retomada
  regions_gap_fe.py, gap_wave.py, torque_flux_arc.py   etapas de dados de tab:regions, tab:airgap, tab:torque-fluxo
  make_figures.py          figuras do artigo (src/postprocess/figures)
  make_tables.py           tabelas do artigo
src/configs/               datagen, training, loss, monitor, batteries/
src/data_gen/              materiais, modelo do motor no FEMM, solução, chunks, parsers do .ans
src/neural_op/             archs, dataloaders, normalização, perdas, laço de treino
src/training/              diretório da run, logs e checkpoints
src/postprocess/           métricas, inferência, regiões, torque, saturação, custo, figures/, plots/
docs/claude/               documentação técnica
docs/static/               figura estática do artigo (motor_geometry.png)
```

## Pipeline (de um clone limpo)

As etapas a, h (varreduras) e i (custo) precisam do Windows com o FEMM. As etapas são
retomáveis; os caminhos padrão são os da seção Convenções.

**a. Raw** (6000 amostras):
```
python -m scripts.generate_raw
```

**b. Datasets em chunks:**
```
python -m scripts.build_datasets
python -m scripts.build_chunks_split
```

**c. Baterias de treino** (6 runs da `bldc`: 3 archs × mse/mae; 2 runs da `split`):
```
python -m scripts.run_battery bldc
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m scripts.run_battery split
```
(no PowerShell: `$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'` antes do comando)

Treino avulso de uma run, fora das baterias: `python -m scripts.train`, com o `NnCfg()` padrão
(`bipartite_mae` = FNO_Bipartite com perda MAE; `src/configs/training.py`).

**d. Predições salvas** das runs no conjunto de teste:
```
python -m scripts.infer_chunks
```

**e. Erro de superfície e a amostra de exibição** (#2184 = P50 do $L_{1,A}$ do FNO2d mae):
```
python -m scripts.postprocess eval
python -m scripts.postprocess surface --pct 50 mae
```

**f. Regiões, entreferro e ferro:**
```
python -m scripts.run_postprocess --steps regions --all --workers 2 --max-ram-gb 24 --resume
python -m scripts.regions_gap_fe
python -m scripts.gap_wave
```

**g. Saturação:**
```
python -m scripts.postprocess saturation
```

**h. Torque** (Arkkio; o batch θe resolve as varreduras no FEMM na primeira vez):
```
python -m scripts.postprocess torque batch --loss mse --femm
python -m scripts.postprocess torque batch --loss mae --cache-only
python -m scripts.postprocess torque scatter --loss mse --n-per-chunk 32 --out resultados/BLDC_138x276/dados/torque/scatter_all
python -m scripts.postprocess torque scatter --loss mae --n-per-chunk 32 --out resultados/BLDC_138x276/dados/torque/scatter_all
python -m scripts.torque_flux_arc
```

Com os dados baixados (seção Dados e modelos treinados), as curvas de torque saem sem o FEMM,
direto das varreduras de `data/temp/torque_theta_e_batch/`:
```
python -m scripts.postprocess torque batch --loss mse --cache-only
python -m scripts.postprocess torque batch --loss mae --cache-only
python -m scripts.make_tables --tab t0
python -m scripts.make_figures --fig F8
```

**i. Custo e tabela de treino:**
```
python -m scripts.postprocess timing all
python -m scripts.postprocess train-table
```

**j. Figuras e tabelas do artigo:**
```
python -m scripts.make_figures --all          # docs/figures/<nome>.{pdf,png,json}
python -m scripts.make_tables --all           # resultados/BLDC_138x276/dados/tab_*.{tex,json}
```

Versão em inglês (mesmo conteúdo e mesmos números; só o texto muda, com ponto decimal):
```
python -m scripts.make_figures --all --lang en --out docs/figures_en   # docs/figures_en/<nome>.{pdf,png,json}
python -m scripts.make_tables --all --lang en                          # dados/tab_<chave>_en.{tex,json}, sem \caption (legendas no Overleaf)
```

## Figuras e tabelas do artigo

Detalhes de cada uma (função, entradas, parâmetros) em `docs/claude/avaliacao.md` §8. Cada saída
tem um `<nome>.json` de proveniência (commit, entradas com sha256, valores, comando).

A coluna "Só dados versionados" indica o que se refaz num clone sem rodar o pipeline, só com os
arquivos de `resultados/BLDC_138x276/dados/` versionados.

| Saída | Comando | Só dados versionados | Precisa também de |
|---|---|---|---|
| F1 `motor_geometry` | — (estática, `docs/static/`) | — | — |
| F2 `arq_fno_gnn`, `arq_fno_bipartite`, `arq_fno_splitgnn` | `make_figures --fig F2` | sim | — |
| F3 `campo_referencia` | `--fig F3` | sim | — |
| F4 `erro_dominio` | `--fig F4` | sim | — |
| F5 `erro_zoom_regioes_fino` | `--fig F5` | não | raw (a), predições (d), runs (c) |
| F6 `permeabilidade_ferro` | `--fig F6` | não | raw, chunks (b), predições, runs |
| F7 `forma_onda_entreferro` | `--fig F7` | não | raw, cache do `gap_wave` (f) |
| F8 `t0_paridade_{mse,mae}` | `--fig F8` | sim | — |
| F9 `representacoes_entrada` | `--fig F9` | não | raw |
| `tab:main`, `tab:regions`, `tab:airgap`, `tab:torque`, `tab:torque-fluxo`, `tab:t0`, `tab:cost`, `tab:hparams` | `make_tables --tab <nome>` ou `--all` | sim | — |

### Dados versionados

Só os arquivos de `resultados/BLDC_138x276/dados/` que `make_figures` e `make_tables` leem estão
no git (exceções explícitas no `.gitignore`; o resto de `resultados/` fica fora). Cada um é gerado
pela etapa indicada do pipeline:

| Arquivo | Etapa | Lido por |
|---|---|---|
| `surface_error/sample_002184_mae.{npz,json}` | e (`surface --pct 50 mae`) | F3, F4, F6 |
| `regions.json` | f (`run_postprocess --steps regions`) | F7, `tab:main`, `tab:regions` |
| `regions_gap_fe.json` | f (`regions_gap_fe`) | `tab:regions` |
| `gap_wave.json` | f (`gap_wave`) | `tab:airgap` |
| `saturation.json` | g (`saturation`) | F6 |
| `torque/theta_e_batch_{mse,mae}_summary.json` | h (`torque batch`) | F8, `tab:t0` |
| `torque/scatter_all/scatter_{mse,mae}.json` | h (`torque scatter`) | `tab:torque`, `tab:t0` |
| `torque/scatter_all/flux_arc_table.json` | h (`torque_flux_arc`) | `tab:torque-fluxo` |
| `timing.json` | i (`timing`) | `tab:cost` |
| `train_table.json` | i (`train-table`: parâmetros, tempos, memória, melhor época, lr, StepLR e `arch_cfg` das runs) | `tab:main`, `tab:hparams` |

Para refazer F2–F4, F8 e as 8 tabelas num clone, basta a instalação:
```
python -m scripts.make_figures --fig F2 F3 F4 F8
python -m scripts.make_tables --all
```
