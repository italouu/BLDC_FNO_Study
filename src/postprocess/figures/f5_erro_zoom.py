"""
F5 erro_zoom_regioes_fino: Δ|B| = | |B|_mod − |B|_FEMM | em 3 janelas (Quina, Interface,
Entreferro) × 4 archs (mae), na resolução de avaliação de cada arch (modo "fino": pedaços
célula ∩ triângulo no FNO2d, 16 subtriângulos da quadratura nas demais), com a coluna da
esquerda mostrando a janela no domínio. Cada linha pinta só a sua região (recortada pela forma
exata: discos de raio d nas quinas, faixa d em Γ sem as quinas, anel do entreferro; ∩ Ω);
escala por linha 0..p99 dos polígonos pintados das 4 archs.

Cálculo: zoom_geom (compute_errors, panel_polys, region_zone, row_mask; mesmas
funções do regions/surface), com as predições salvas em data/temp/inference
(data.saved_points) no lugar da inferência. Desenho: render() abaixo (o do script original, com
textos e rótulos do pacote).
"""
import numpy as np

from src.postprocess.figures import config as C
from src.postprocess.figures.strings import T, num

PERCENTILE = 99.0
CMAP = 'viridis'
ROW_LABEL = {'Quina': 'row_corner', 'Interface': 'row_interface', 'Entreferro': 'row_gap'}


def render(D, windows, fine=True, percentile=PERCENTILE, d=None, show_band=False, cmap=CMAP):
    """Grade 3 × 5 (linhas = janelas; colunas = domínio com o retângulo da janela + 4 archs),
    uma colorbar por linha (-> fig, report)."""
    import matplotlib.pyplot as plt
    import shapely
    from matplotlib.collections import LineCollection, PathCollection
    from matplotlib.colors import Normalize
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    from src.postprocess.figures.zoom_geom import (ROW_REGION, _band_boundary, _box, _draw_domain,
                                                   _tris_in_window, panel_polys, region_zone,
                                                   row_mask)
    from src.postprocess.plots.errors import OUT_OMEGA_COLOR
    W = C.WIDE_IN
    d = D['d'] if d is None else d
    archs = [a for a in C.ARCHS if a in D['E']]
    lab = C.ARCH_LABEL
    xy, tri, iface = D['xy'], D['tri'], D['iface']
    report = dict(mode='fine' if fine else 'coarse', percentile=percentile, rows={})

    # layout absoluto (polegadas)
    w_lab, w_cb, w_cbl, gap, gap_cb, h_t, gap_r, h_b = 0.16, 0.07, 0.50, 0.05, 0.06, 0.17, 0.07, 0.05
    pw = (W - w_lab - 4 * gap - gap_cb - w_cb - w_cbl) / 5
    ph = pw
    H = h_t + 3 * ph + 2 * gap_r + h_b
    fig = plt.figure(figsize=(W, H))
    for i, rname in enumerate(windows):
        box = _box(windows[rname])
        x0, x1, y0, y1 = box
        reg = ROW_REGION.get(rname, 'entreferro')
        zone = shapely.intersection(region_zone(D, reg, box), shapely.box(x0, y0, x1, y1))
        Pz = {a: panel_polys(D, a, box, fine, row_mask(D, a, reg), zone) for a in archs}
        P = {a: v[:3] for a, v in Pz.items()}
        zone_check = {lab[a]: float(abs(v[3] / zone.area - 1)) for a, v in Pz.items()}
        vals = np.concatenate([v[om] for _, v, om in P.values()])
        vmax = float(np.percentile(vals, percentile))
        over = {a: int((v[om] > vmax).sum()) for a, (_, v, om) in P.items()}
        norm = Normalize(0.0, vmax)
        yb = H - h_t - (i + 1) * ph - i * gap_r
        tw = _tris_in_window(xy, tri, box)
        ed = np.sort(np.concatenate([tri[tw][:, [0, 1]], tri[tw][:, [1, 2]], tri[tw][:, [2, 0]]]), axis=1)
        mesh_seg = xy[np.unique(ed, axis=0)]
        band = _band_boundary(D, box, d) if show_band else None
        axd = fig.add_axes([w_lab / W, yb / H, pw / W, ph / H])
        _draw_domain(axd, D, windows[rname])
        if i == 0:
            axd.set_title(T('col_domain'), pad=4)
        for j, a in enumerate(archs):
            polys, v, om = P[a]
            ax = fig.add_axes([(w_lab + (j + 1) * (pw + gap)) / W, yb / H, pw / W, ph / H])
            cols = plt.get_cmap(cmap)(norm(v))
            ax.set_facecolor(OUT_OMEGA_COLOR)            # fora da região (e de Ω): cinza
            ax.add_collection(PathCollection(polys, facecolors=cols, edgecolors=cols, linewidths=0.1))
            ax.add_collection(LineCollection(mesh_seg, colors='0.5', linewidths=0.2, alpha=0.4))
            ax.add_collection(LineCollection(xy[iface], colors='k', linewidths=0.6))
            if band is not None:
                for g in getattr(band, 'geoms', [band]):
                    if not g.is_empty:
                        c = np.asarray(g.coords)
                        ax.plot(c[:, 0], c[:, 1], ls=(0, (2, 1.5)), color='w', lw=0.5)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect('equal')
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.5)
            if i == 0:
                ax.set_title(lab[a], pad=4)
        fig.text(0.5 * w_lab / W, (yb + ph / 2) / H, T(ROW_LABEL[rname]), rotation=90,
                 ha='center', va='center')
        cax = fig.add_axes([(w_lab + 5 * pw + 4 * gap + gap_cb) / W, yb / H, w_cb / W, ph / H])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.ax.yaxis.set_major_locator(MaxNLocator(5))
        cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v)))
        cb.ax.grid(False)
        cb.outline.set_linewidth(0.5)
        cb.set_label(T('cb_dB'))
        report['rows'][rname] = dict(
            window=dict(cx=windows[rname][0], cy=windows[rname][1], side=windows[rname][2]),
            vmax_T=vmax, n_values=int(len(vals)),
            above_vmax={lab[a]: over[a] for a in archs},
            n_polys={lab[a]: int(len(P[a][1])) for a in archs},
            max_T={lab[a]: float(P[a][1][P[a][2]].max()) for a in archs},
            region=str(reg), zone_area_mm2=float(zone.area), zone_area_rel_diff=zone_check)
        report['rows'][rname]['_values'] = {a: P[a][1][P[a][2]] for a in archs}   # regressão
    report['size_in'] = [W, H]
    return fig, report


def compute(sample_idx=C.DISPLAY_SAMPLE, loss=C.LOSS):
    """Erros nos pontos de avaliação das 4 archs com as predições salvas -> (D, runs)."""
    from src.postprocess.figures.zoom_geom import compute_errors
    from src.postprocess.figures.data import article_runs, saved_points
    runs = article_runs(loss, sample_idx)
    D = compute_errors(sample_idx, loss, runs=runs, points=saved_points(sample_idx))
    return D, runs


def make_f5(sample_idx=C.DISPLAY_SAMPLE, loss=C.LOSS, D=None):
    from src.postprocess.figures.zoom_geom import DEFAULT_WINDOWS
    from src.postprocess.samples import sample_path
    runs = None
    if D is None:
        D, runs = compute(sample_idx, loss)
    fig, rep = render(D, DEFAULT_WINDOWS, fine=True)
    meta = dict(sample=sample_idx, loss=loss, sample_rule=C.DISPLAY_SAMPLE_RULE,
                runs={C.ARCH_LABEL[r['arch']]: {k: r[k] for k in ('run_dir', 'epoch', 'ckpt', 'pred')}
                      for r in (runs or {}).values()},
                inputs=[str(sample_path(sample_idx))] + [r['pred'] for r in (runs or {}).values()],
                params=dict(mode='fino', d_mm=D['d'], percentile=PERCENTILE, cmap=CMAP,
                            font_pt=C.FONT_PT, width_in=rep['size_in'][0], height_in=rep['size_in'][1],
                            rows={k: {kk: vv for kk, vv in v.items() if kk != '_values'}
                                  for k, v in rep['rows'].items()}))
    return fig, meta, rep


FIGURES = {
    'F5': dict(name='erro_zoom_regioes_fino', make=lambda **kw: make_f5(**kw)[:2], font=C.FONT_PT,
               tight=False),
}
