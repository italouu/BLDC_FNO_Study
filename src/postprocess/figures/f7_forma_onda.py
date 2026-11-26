"""
F7 forma_onda_entreferro: B_r e B_θ no arco do meio do entreferro (r_m = (r_1 + r_2)/2,
Δθ = 0,05°, setor 0°–120°, o arco do scripts/gap_wave) na amostra de exibição, uma linha por arch
(mae): B_r no eixo esquerdo (tom escuro), B_θ no direito (tom claro), referência do FEMM em
preto / cinza. Fundo de cada linha: os elementos da malha na faixa r_m ± h em (θ, r), cheios por
material (ímã por polaridade), e o arco r_m tracejado.

Campos no arco: scripts/gap_wave.arc_fields (predições salvas em data/temp/inference), em cache em
data/temp/gap_wave/arc_<idx>.npz; conferidos contra o checkpoint do scripts/gap_wave
(data/temp/gap_wave/sample_<idx>.npz).
"""
import json

import numpy as np

from src.postprocess.figures import config as C
from src.postprocess.figures.strings import T, num

WIDTH, HEIGHT = C.WIDE_IN, 6.4
H_FACTOR = 3.0                    # h = H_FACTOR · gap/2 (limitado ao back iron e à coroa)
STEP_DEG = 0.05
BG_ALPHA = 0.13
REF_T = '0.6'                     # referência de B_θ (cinza); B_r em preto
# fundo: material_id; ímãs pela polaridade (21: M = +1; 22: M = −1); ar (1) não é desenhado
MAT_STYLE = {0: ('mat_iron', '#1e9e3c'), 21: ('mat_mag_pos', '#d62728'),
             22: ('mat_mag_neg', '#1f5fd6'), 3: ('mat_copper', '#f07800')}


def arc_data(idx):
    from scripts import gap_wave as gw
    cache = gw.CKPT / f'arc_{idx:06d}.npz'
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}, cache
    _, _, pred, radii = gw._setup()
    r1, r2 = radii[idx]
    F = gw.arc_fields(idx, pred, r1, r2, STEP_DEG)
    out = dict(theta=F['theta'], ref=F['ref'], r1=r1, r2=r2, rm=F['rm'],
               n_nonvac=F['checks']['n_nonvac'], **{k: F['runs'][k] for k in gw.RUN_KEYS})
    np.savez(cache, **out)
    return out, cache


def mesh_band(idx, rlo, rhi):
    """Triângulos (θ°, r) com alguma parte na faixa, unidos por material -> {mat: geometria}."""
    import shapely
    from src.data_gen.parsers.ans_parsing import _parse_label_materials, read_ans
    from src.postprocess.samples import sample_path
    ans = read_ans(sample_path(idx))
    xy = np.stack([ans.mesh.x, ans.mesh.y], axis=1).astype(np.float64)
    tri = ans.elems[:, :3].astype(np.int64)
    lmat, _, lM = _parse_label_materials(ans.lines)
    emat = lmat[ans.elems[:, 3]].astype(np.int64)
    eM = lM[ans.elems[:, 3]]
    mag = emat == 2
    emat[mag] = np.where(eM[mag] > 0, 21, 22)
    r = np.hypot(xy[:, 0], xy[:, 1])
    th = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
    rt = r[tri]
    sel = (rt.max(1) >= rlo - 0.5) & (rt.min(1) <= rhi + 0.5)
    P = np.stack([th[tri[sel]], rt[sel]], axis=-1)
    polys = shapely.polygons(P)
    return {int(m): shapely.union_all(polys[emat[sel] == m], grid_size=1e-9)
            for m in np.unique(emat[sel])}


def _geom_path(g):
    from matplotlib.path import Path as MPath
    parts = list(g.geoms) if hasattr(g, 'geoms') else [g]
    verts, codes = [], []
    for p in parts:
        if p.geom_type != 'Polygon':
            continue
        for ring in [p.exterior, *p.interiors]:
            c = np.asarray(ring.coords)
            verts.append(c)
            codes.append(np.r_[MPath.MOVETO, np.full(len(c) - 2, MPath.LINETO), MPath.CLOSEPOLY])
    return MPath(np.concatenate(verts), np.concatenate(codes)) if verts else None


def compute(idx=C.DISPLAY_SAMPLE, loss=C.LOSS):
    from scripts import gap_wave as gw
    from src.postprocess.samples import design_rows, sample_path
    D, cache = arc_data(idx)
    assert int(D['n_nonvac']) == 0
    reg = json.loads((C.DADOS / 'regions.json').read_text(encoding='utf-8'))
    b_ref = float(reg['runs']['FNO2d_mae']['B_ref_global'])
    ck = gw.CKPT / f'sample_{idx:06d}.npz'
    with np.load(ck) as z:
        E_ck = z['E']
    E_now = np.array([np.abs(D[k] - D['ref']).mean(0) for k in gw.RUN_KEYS])
    assert np.allclose(E_now, E_ck, rtol=1e-9, atol=1e-12), np.abs(E_now - E_ck).max()

    row = design_rows()[idx]
    r1, r2, rm = float(D['r1']), float(D['r2']), float(D['rm'])
    gap = r2 - r1
    r_back = r2 + float(row['pole_thickness [mm]'])
    r_yoke = float(row['stator_outer_diameter [mm]']) / 2 - sum(
        float(row[f'slot_Hs{i} [mm]']) for i in (0, 1, 2))
    h = min(H_FACTOR * gap / 2, r_back - rm, rm - r_yoke)
    rlo, rhi = rm - h, rm + h
    bg = mesh_band(idx, rlo, rhi)
    keys = [f'{a}_{loss}' for a in C.ARCHS]
    dB = {k: 100 * np.hypot(*(D[k] - D['ref']).T) / b_ref for k in keys}
    info = dict(B_ref_T=b_ref, passo_deg=STEP_DEG, setor_deg=[0, 120],
                r1_mm=r1, r2_mm=r2, rm_mm=rm, gap_mm=gap, h_mm=h, h_factor=H_FACTOR,
                faixa_mm=[rlo, rhi], r_back_iron_mm=r_back, r_fundo_ranhura_mm=r_yoke,
                materiais_no_fundo=[MAT_STYLE[m][0] if m in MAT_STYLE else 'mat_air' for m in sorted(bg)],
                bg_alpha=BG_ALPHA, conferencia_tab_gap_wave_max_abs=float(np.abs(E_now - E_ck).max()),
                eps_arco_pct={k: dict(eps_r=100 * float(np.abs(D[k] - D['ref'])[:, 0].mean()) / b_ref,
                                      eps_t=100 * float(np.abs(D[k] - D['ref'])[:, 1].mean()) / b_ref,
                                      dB_mean=float(dB[k].mean()), dB_max=float(dB[k].max()))
                              for k in keys})
    runs = {C.ARCH_LABEL[a]: dict(run_dir=reg['runs'][f'{a}_{loss}']['run_dir'],
                                  best_epoch=reg['runs'][f'{a}_{loss}']['best_epoch'])
            for a in C.ARCHS}
    inputs = [cache, ck, C.DADOS / 'regions.json', sample_path(idx)]
    return dict(D=D, bg=bg, rlo=rlo, rhi=rhi, rm=rm, keys=keys), info, runs, inputs


def draw(D, bg, rlo, rhi, rm, keys):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, PathPatch
    from src.postprocess.plots.primitives import MODEL_COLOR

    def light(col, f=0.5):
        """Tom claro: mistura com branco (f = fração da cor original)."""
        return tuple(1 - f * (1 - np.array(to_rgb(col))))

    def draw_bg(fig, ax):
        """Fundo desenrolado num eixo próprio atrás de ax: faixa [rlo, rhi] = altura do eixo."""
        axb = fig.add_axes(ax.get_position(), zorder=0)
        axb.set_xlim(0, 120)
        axb.set_ylim(rlo, rhi)
        axb.axis('off')
        for m, g in bg.items():
            if m not in MAT_STYLE:
                continue
            pth = _geom_path(g)
            if pth is not None:
                axb.add_patch(PathPatch(pth, facecolor=MAT_STYLE[m][1], edgecolor='none',
                                        alpha=BG_ALPHA, lw=0))
        axb.axhline(rm, color='0.35', lw=0.5, ls=(0, (4, 3)))

    th = np.degrees(D['theta'])
    fmt = plt.FuncFormatter(lambda v, _: num(v))
    lim_r = 1.06 * max(np.abs(D[k][:, 0]).max() for k in ['ref', *keys])
    lim_t = 1.06 * max(np.abs(D[k][:, 1]).max() for k in ['ref', *keys])
    plt.rcParams.update({'axes.grid': False})
    fig, axs = plt.subplots(len(C.ARCHS), 1, sharex=True, figsize=(WIDTH, HEIGHT))
    fig.subplots_adjust(left=0.075, right=0.925, top=0.875, bottom=0.065, hspace=0.32)
    for ax, k, ar in zip(axs, keys, C.ARCHS):
        draw_bg(fig, ax)
        axt = ax.twinx()
        for z, x in enumerate((ax, axt), 1):
            x.set_zorder(z)
            x.patch.set_visible(False)
            x.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        axt.spines['left'].set_visible(False)
        axt.spines['right'].set_visible(True)
        c = MODEL_COLOR[ar]
        ax.plot(th, D['ref'][:, 0], color='k', lw=1.3, zorder=3)
        ax.plot(th, D[k][:, 0], color=c, lw=0.8, zorder=4)
        axt.plot(th, D['ref'][:, 1], color=REF_T, lw=1.3, zorder=3)
        axt.plot(th, D[k][:, 1], color=light(c), lw=0.8, zorder=4)
        ax.set_ylim(-lim_r, lim_r)
        axt.set_ylim(-lim_t, lim_t)
        ax.set_xlim(0, 120)
        ax.set_ylabel(T('f7_Br'))
        axt.set_ylabel(T('f7_Bt'))
        ax.yaxis.set_major_formatter(fmt)
        axt.yaxis.set_major_formatter(fmt)
        ax.set_title(C.ARCH_LABEL[ar], loc='left', pad=2, color=c)
    axs[-1].set_xticks(np.arange(0, 121, 10))
    axs[-1].set_xlabel(T('f7_theta'))
    # cada entrada de curva = par (B_r escuro, B_θ claro)
    pair = lambda c1, c2: (Line2D([], [], color=c1, lw=1.3), Line2D([], [], color=c2, lw=1.3))
    handles = [pair('k', REF_T)] + [pair(MODEL_COLOR[a], light(MODEL_COLOR[a])) for a in C.ARCHS]
    labels = [T('f7_ref')] + [C.ARCH_LABEL[a] for a in C.ARCHS]
    for m in sorted(bg):
        if m in MAT_STYLE:
            handles.append(Patch(facecolor=MAT_STYLE[m][1], alpha=min(1, 3 * BG_ALPHA),
                                 edgecolor='none'))
            labels.append(T(MAT_STYLE[m][0]))
    handles.append(Line2D([], [], color='0.35', lw=0.5, ls=(0, (4, 3))))
    labels.append(T('f7_arc'))
    fig.legend(handles, labels, loc='upper center', ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=3.0, columnspacing=1.4,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
               title=T('f7_legend_title'), title_fontsize=C.FONT_PT)
    return fig


def make_f7(sample_idx=C.DISPLAY_SAMPLE, loss=C.LOSS, S=None):
    S_, info, runs, inputs = S if S is not None else compute(sample_idx, loss)
    fig = draw(**S_)
    meta = dict(sample=sample_idx, loss=loss, sample_rule=C.DISPLAY_SAMPLE_RULE, runs=runs,
                inputs=[str(p) for p in inputs],
                params=dict(layout='arch', font_pt=C.FONT_PT, width_in=WIDTH, height_in=HEIGHT, **info))
    return fig, meta


FIGURES = {
    'F7': dict(name='forma_onda_entreferro', make=make_f7, font=C.FONT_PT, tight=False),
}
