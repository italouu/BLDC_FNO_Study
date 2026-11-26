"""
src/postprocess/
----------------
Pós-processamento oficial (só gabarito SMOOTH): métricas, inferência a partir de
runs salvas, amostras do raw e figuras do artigo. Nada aqui treina.

Executáveis: scripts/postprocess.py (etapas de dados), scripts/make_figures.py (figuras do
artigo, em docs/figures/) e scripts/make_tables.py (tabelas do artigo).
Saída: resultados/<dataset>/dados/ — só dados, sem código; data/logs/
fica apenas com o que vem direto do treino.
Regra de dependência: pode importar de src.configs, src.neural_op e src.data_gen;
nenhum desses importa de src.postprocess (evita ciclos).

Módulos:
  metrics    — erro de |B| (Accum, pesos de área, piso da grade)
  fields     — operações sobre o campo (|B|, nós ↔ elementos, cópias do Split)
  inference  — reconstrução da run a partir do log + predição
  samples    — amostras do raw (designs, subsets, parse smooth)
  train_table — tabela de treinamento a partir dos logs das runs
  regions    — fronteiras entre materiais na malha (contornos, estratificação espacial)
  torque     — torque pelo método de Arkkio (média do tensor de Maxwell na faixa de ar do
               entreferro): referência do projeto, mesma fórmula no GT e nas predições
  flux_linkage_arc — estimativa do torque de excitação pelo fluxo concatenado (Faraday num
               arco único por bobina), alternativa ao Arkkio nas predições
  saturation — curva B-H do aço (interpolação do FEMM) e pontos de operação
  timing     — custo computacional (FEMM × pré-processamento + inferência)
  chunk_inference — predições salvas dos chunks (data/temp/inference)
  plots/     — estilo comum e mapa de erro de superfície
  figures/   — figuras do artigo (F2–F9), uma por arquivo; config, textos pt/en e proveniência
"""
