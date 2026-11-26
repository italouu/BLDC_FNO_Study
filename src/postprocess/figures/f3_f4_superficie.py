"""
F3 campo_referencia: |B| de referência (FEMM suavizado, média por triângulo nos pontos de
quadratura da malha), 1 painel, escala 0..B_VMAX.
F4 erro_dominio: erro de superfície por triângulo (Σ e·w / Σ w, surface_error_per_triangle) das
4 archs na representação nativa de cada uma (grade, P1_nos, P0_elem, P1_mat), em 2×2, mesma
escala: vmax = p99 dos 4 mapas em Ω, para cima em 0,01 T; fora de Ω em cinza.

Entrada: dados/surface_error/sample_<idx>_<loss>.{npz,json}, gravados pelo
`postprocess surface` (mesmos mapas que geravam as figuras; nada de inferência aqui).
"""
import numpy as np

from src.postprocess.figures import config as C
from src.postprocess.figures.data import surface_maps
from src.postprocess.figures.output import fit_width
from src.postprocess.figures.strings import T, num

CMAP = 'viridis'


def _tick(v, _=None):
    return num(v, '.1f')


def _maps(sample_idx, loss):
    Z, J, inputs = surface_maps(sample_idx, loss)
    keep = Z['in_omega'].astype(bool)
    E = [Z[f'e_tri_{a}'] for a in C.ARCHS]
    p99 = float(np.percentile(np.concatenate([e[keep] for e in E]), 99))
    vmax = float(np.ceil(round(p99 * 100, 9)) / 100)
    # conferência: a escala refeita do .npz é a registrada pelo surface
    assert abs(p99 - J['p99_T']) < 1e-12 and vmax == J['vmax_T'], (p99, vmax, J['p99_T'], J['vmax_T'])
    return Z, J, E, keep, vmax, p99, inputs


def _common_meta(J, sample_idx, loss, inputs):
    return dict(sample=sample_idx, loss=loss, sample_rule=C.DISPLAY_SAMPLE_RULE,
                runs={C.ARCH_LABEL[a]: J['runs'][a] for a in C.ARCHS},
                inputs=[str(p) for p in inputs])


def make_f3(sample_idx=C.DISPLAY_SAMPLE, loss=C.LOSS):
    from src.postprocess.plots.errors import fig_surface_error_grid
    from src.postprocess.plots.primitives import B_VMAX
    Z, J, _, keep, _, _, inputs = _maps(sample_idx, loss)

    def draw(w):
        fig = fig_surface_error_grid(Z['xy'], Z['elems'], [Z['b_tri_ref']], [T('panel_ref')], keep,
                                     Z['iface_edges'], B_VMAX, cmap=CMAP, ncols=1, width_in=w,
                                     tick_step=0.5, cb_label=T('cb_B_ref'), tick_fmt=_tick)
        meta = _common_meta(J, sample_idx, loss, inputs)
        meta['runs'] = None                                    # só a referência (FEMM)
        meta['params'] = dict(field='|B| do FEMM suavizado, média por triângulo nos pontos de '
                                    'quadratura da malha', vmin_T=0.0, vmax_T=B_VMAX, cmap=CMAP,
                              tick_step_T=0.5, font_pt=C.FONT_MAP_PT, width_in=C.COL_IN)
        return fig, meta
    return fit_width(draw, C.COL_IN)


def make_f4(sample_idx=C.DISPLAY_SAMPLE, loss=C.LOSS):
    from src.postprocess.plots.errors import fig_surface_error_grid
    Z, J, E, keep, vmax, p99, inputs = _maps(sample_idx, loss)

    def draw(w):
        fig = fig_surface_error_grid(Z['xy'], Z['elems'], E, [C.ARCH_LABEL[a] for a in C.ARCHS],
                                     keep, Z['iface_edges'], vmax, cmap=CMAP, width_in=w,
                                     cb_label=T('cb_err_abs'), tick_fmt=_tick)
        meta = _common_meta(J, sample_idx, loss, inputs)
        meta['params'] = dict(vmax_T=vmax, vmax_rule='p99 de e_tri das 4 archs em Ω, para cima em 0,01 T',
                              p99_T=p99, vmin_T=0.0, cmap=CMAP, tick_step_T=0.1,
                              font_pt=C.FONT_MAP_PT, width_in=C.WIDE_IN,
                              surfaces={C.ARCH_LABEL[a]: J['erros'][a]['surface_kind'] for a in C.ARCHS},
                              L1_A_pct_omega={C.ARCH_LABEL[a]: J['erros'][a]['L1_A_pct'] for a in C.ARCHS})
        return fig, meta
    return fit_width(draw, C.WIDE_IN)


FIGURES = {
    'F3': dict(name='campo_referencia', make=make_f3, font=C.FONT_MAP_PT, tight=True),
    'F4': dict(name='erro_dominio', make=make_f4, font=C.FONT_MAP_PT, tight=True),
}
