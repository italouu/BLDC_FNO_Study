"""
Constantes únicas das figuras do artigo: pasta de saída, larguras, fontes, archs, rótulos,
cores e a amostra de exibição. Todas as figuras do pacote leem daqui.
"""
from pathlib import Path

from src.postprocess.plots.primitives import MODEL_COLOR  # noqa: F401  (cor única por arch)

ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = ROOT / 'docs' / 'figures'            # saída padrão (nomes = Images/ do Overleaf)
DADOS = ROOT / 'resultados' / 'BLDC_138x276' / 'dados'

# larguras IEEE [in]
COL_IN = 3.5                                   # uma coluna
WIDE_IN = 7.16                                 # duas colunas (figure*)

# fontes [pt] (Times New Roman, apply_article_style)
FONT_PT = 8                                    # padrão das figuras do artigo
FONT_MAP_PT = 10                               # mapas de domínio inteiro (F3, F4), pedido 2026-11-12
FONT_DIAGRAM_PT = 10.5                         # diagramas (F2): figura a 0,32 da largura no artigo
DPI = 300                                      # PNG e partes rasterizadas do PDF

# archs do artigo (ordem dos painéis) e loss das figuras de 1 amostra
ARCHS = ('FNO2d', 'FNO_GNN', 'FNO_BipartiteGNN', 'FNO_SplitGNN')
LOSS = 'mae'

# Rótulo de cada arch no artigo: troca só aqui.
ARCH_LABEL = {'FNO2d': 'FNO2d', 'FNO_GNN': 'FNO_GNN', 'FNO_BipartiteGNN': 'FNO_Bipartite',
              'FNO_SplitGNN': 'FNO_SplitGNN'}

# Amostra de exibição (todas as figuras de 1 amostra: F3, F4, F5, F6, F7)
DISPLAY_SAMPLE = 2184
DISPLAY_SAMPLE_RULE = dict(
    criterio='P50 do L1_A de superfície da run FNO2d_mae no conjunto de teste (608 amostras), '
             'domínio inteiro (sem Ω), np.percentile(..., method="lower"); a amostra é a de '
             'L1_A mais próximo desse valor',
    funcao='scripts.postprocess._pick_by_pct (surface --pct 50 --ref-run FNO2d_mae)',
    fonte='resultados/BLDC_138x276/dados/eval_smooth_per_sample.npz',
    registro='resultados/BLDC_138x276/dados/surface_error/sample_002184_mae_P50.json',
    L1_A_ref_T=0.029395049681768867,
)
