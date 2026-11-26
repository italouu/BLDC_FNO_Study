"""
Mapa de erro de superfície no domínio (fig_surface_error_grid, F3/F4 do artigo) e a cor dos
triângulos fora de Ω (OUT_OMEGA_COLOR, também no F5).
"""
import numpy as np


OUT_OMEGA_COLOR = '#ececec'      # triângulos fora de Ω nos mapas de erro (sem cor da escala)


def _OUT_CMAP():
    from matplotlib.colors import ListedColormap
    return ListedColormap([OUT_OMEGA_COLOR])


ARTICLE_WIDE_IN = 18.0 / 2.54    # largura de 2 colunas (figure*)


def fig_surface_error_grid(xy, elems, E_list, labels, in_omega, iface, vmax, cmap='viridis',
                           ncols=2, width_in=ARTICLE_WIDE_IN, tick_step=0.1, cb_label='[T]',
                           tick_fmt=None):
    """Erro no domínio de várias archs numa figura só (artigo): painéis e_tri [M] em grade
    ncols × ceil(n/ncols), MESMA escala (vmin = 0, vmax dado) e UMA colorbar vertical à direita
    (sem seta, só a unidade); serve também para 1 painel (ex.: |B| de referência, ncols=1); fora de Ω em cinza claro; sem
    contorno dos materiais (iface não é desenhado; mantido na assinatura); nome da arch centralizado acima de cada painel.
    Ticks da colorbar a cada tick_step (T). Sem título. Usar com primitives.apply_article_style()
    dentro de plt.rc_context()."""
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.collections import LineCollection
    from matplotlib.ticker import FuncFormatter, MultipleLocator
    keep = np.asarray(in_omega, bool)
    t_in = mtri.Triangulation(xy[:, 0], xy[:, 1], triangles=elems, mask=~keep)
    t_out = mtri.Triangulation(xy[:, 0], xy[:, 1], triangles=elems, mask=keep) if not keep.all() else None
    x0, x1 = float(xy[:, 0].min()), float(xy[:, 0].max())
    y0, y1 = float(xy[:, 1].min()), float(xy[:, 1].max())
    n = len(E_list)
    nrows = -(-n // ncols)
    gap = 0.08                                    # espaço entre painéis (pol.)
    w_cb = 0.55                                   # faixa da colorbar vertical (pol.)
    h_t = 0.26                                    # faixa do nome acima de cada painel (pol.)
    pw = (width_in - w_cb - gap * (ncols - 1)) / ncols
    ph = pw * (y1 - y0) / (x1 - x0)
    H = nrows * (ph + h_t) + (nrows - 1) * gap
    fig = plt.figure(figsize=(width_in, H))
    m = None
    for i, (e, lab) in enumerate(zip(E_list, labels)):
        r, c = divmod(i, ncols)
        ax = fig.add_axes([c * (pw + gap) / width_in, (H - (r + 1) * (ph + h_t) - r * gap) / H,
                           pw / width_in, ph / H])
        m = ax.tripcolor(t_in, facecolors=e, cmap=cmap, vmin=0, vmax=vmax, rasterized=True)
        if t_out is not None:
            ax.tripcolor(t_out, facecolors=np.zeros(len(elems)), cmap=_OUT_CMAP(), vmin=0, vmax=1,
                         rasterized=True)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(lab, pad=7)
    x_cb = (ncols * pw + (ncols - 1) * gap + 0.12) / width_in
    cax = fig.add_axes([x_cb, 0.0, 0.08 / width_in, (H - h_t) / H])
    cb = fig.colorbar(m, cax=cax, orientation='vertical')
    cb.ax.yaxis.set_major_locator(MultipleLocator(tick_step))
    cb.ax.yaxis.set_major_formatter(FuncFormatter(
        tick_fmt or (lambda v, _: f'{v:.1f}'.replace('.', ','))))
    cb.ax.grid(False)                             # o apply_style liga a grade nos eixos
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.4, length=2)
    cb.set_label(cb_label)
    return fig
