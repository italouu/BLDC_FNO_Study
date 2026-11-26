"""
F8 t0_paridade_{mse,mae}: paridade do T0 (ajuste T ≈ T0 + A·cos(θe − φ) do summarize_batch)
das 4 archs, uma figura por perda, mesmos limites nas duas. Sem letra (a)/(b) dentro da imagem:
no artigo as duas entram como subfiguras (subcaption).

Só a figura (a tab_t0.tex sai de scripts/make_tables). Entradas: dados/torque/theta_e_batch_{mse,mae}_summary.json (per_sample: T0_ref, dT0).
"""
import json

import numpy as np

from src.postprocess.figures import config as C
from src.postprocess.figures.strings import T, num

TORQUE = C.DADOS / 'torque'
LOSSES = ('mse', 'mae')
WIDTH = C.COL_IN                  # largura da página (recorte tight); a figura é quadrada
PAD_FRAC = 0.05                   # margem dos limites comuns (fração da faixa)


def summary_path(loss):
    return TORQUE / f'theta_e_batch_{loss}_summary.json'


def t0_points():
    """{(loss, arch): (T0_ref, T0_pred)} e os limites comuns (iguais nas duas perdas)."""
    out = {}
    for l in LOSSES:
        summ = json.loads(summary_path(l).read_text(encoding='utf-8'))
        for a in C.ARCHS:
            ps = summ['per_sample']['pred_' + a]
            t0r = np.array([p['T0_ref'] for p in ps])
            out[l, a] = (t0r, t0r + np.array([p['dT0'] for p in ps]))
    allv = np.concatenate([np.r_[x, y] for x, y in out.values()])
    pad = PAD_FRAC * np.ptp(allv)
    return out, (allv.min() - pad, allv.max() + pad)


def draw(P, lim, loss, w=WIDTH):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from src.postprocess.plots.primitives import MODEL_COLOR
    fmt = FuncFormatter(lambda v, _: num(v))
    fig, ax = plt.subplots(figsize=(w, w))
    ax.plot(lim, lim, '-', color='#9a9893', lw=0.9, zorder=1, label=T('f8_identity'))
    for a in C.ARCHS:
        x, y = P[loss, a]
        ax.scatter(x, y, s=4, color=MODEL_COLOR[a], edgecolor='white', linewidth=0.15, alpha=0.9,
                   zorder=3 if a == 'FNO_SplitGNN' else 2, label=C.ARCH_LABEL[a])
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect('equal')
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel(T('f8_x'))
    ax.set_ylabel(T('f8_y'))
    ax.legend(frameon=False, loc='lower right', handletextpad=0.3, markerscale=2.5)
    fig.tight_layout()
    return fig


def make_f8(loss):
    from src.postprocess.figures.output import fit_width
    P, lim = t0_points()
    stats = {C.ARCH_LABEL[a]: dict(n=int(len(P[loss, a][0])),
                                   dT0_mean=float(np.mean(P[loss, a][1] - P[loss, a][0])),
                                   dT0_std_ddof1=float(np.std(P[loss, a][1] - P[loss, a][0], ddof=1)))
             for a in C.ARCHS}

    def make(w):
        meta = dict(loss=loss, inputs=[str(summary_path(l)) for l in LOSSES],
                    params=dict(width_in=WIDTH, lim_mNm=[float(v) for v in lim], pad_frac=PAD_FRAC,
                                limites='comuns às duas perdas (mín/máx de T0_ref e T0_pred das 4 '
                                        'archs × 2 perdas ± 5% da faixa)', font_pt=C.FONT_PT,
                                stats=stats))
        return draw(P, lim, loss, w), meta
    return fit_width(make, WIDTH)


FIGURES = {
    f'F8_{l}': dict(name=f't0_paridade_{l}', make=(lambda l=l: make_f8(l)), font=C.FONT_PT, tight=True)
    for l in LOSSES
}
