"""
Figuras do artigo: um arquivo por figura, constantes em config.py, textos (pt/en) em
strings.py, gravação em output.py. Ponto de entrada: scripts/make_figures.py.

  F2  f2_arquiteturas   arq_{fno_gnn,fno_bipartite,fno_splitgnn}
  F3  f3_f4_superficie  campo_referencia
  F4  f3_f4_superficie  erro_dominio
  F5  f5_erro_zoom      erro_zoom_regioes_fino
  F6  f6_permeabilidade permeabilidade_ferro
  F7  f7_forma_onda     forma_onda_entreferro
  F8  f8_t0_paridade    t0_paridade_{mse,mae}
  F9  f9_representacoes representacoes_entrada

F1 (motor_geometry) é estática: não é gerada aqui.

Nada aqui faz inferência ou recalcula métricas: as figuras leem os dados já salvos
(resultados/.../dados, data/temp/inference) e reaproveitam as funções do pós-processamento.
"""


def registry():
    """{id: dict(name, make, font, tight)}; F2 tem 4 entradas (F2_<arch>), F8 tem 2 (F8_<loss>)."""
    from src.postprocess.figures import (f2_arquiteturas, f3_f4_superficie, f5_erro_zoom,
                                         f6_permeabilidade, f7_forma_onda, f8_t0_paridade,
                                         f9_representacoes)
    out = {}
    for m in (f2_arquiteturas, f3_f4_superficie, f5_erro_zoom, f6_permeabilidade, f7_forma_onda,
              f8_t0_paridade, f9_representacoes):
        out.update(m.FIGURES)
    return out
