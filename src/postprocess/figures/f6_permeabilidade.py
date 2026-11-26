"""
F6 permeabilidade_ferro: curva B-H do iron_1008 colorida por μ_r(B) (B vertical, H em log),
escala de μ_r (log, do mínimo na faixa ao máximo μ_r(B*)) e o domínio com Ω_fe colorido por
μ_r(|B|) do campo previsto pelo FNO_SplitGNN mae (N_base, P1 por material); o resto de Ω em
cinza, interfaces em preto.

Fontes (nada de inferência nem de métrica nova):
  - curva B-H: motor_constants.FEMM_MATERIAL_DEFS['iron_1008']['bh'], conferida contra
    dados/saturation.json, com a interpolação do FEMM (saturation.FemmBH);
  - μ_r(B) = μ_eff secante = |B|/(μ0·H(|B|)) (FemmBH.mu_eff);
  - malha, Ω e interfaces: dados/surface_error/sample_XXXXXX_mae.npz;
  - material por elemento: μ_r cru do chunk de teste da FNO_BipartiteGNN (node_x[:, 2]);
  - faixa de B: 0 até o máximo de |B| no ferro nos chunks de teste da FNO_BipartiteGNN (centróide),
    arredondado para cima em 0,1 T;
  - |B| previsto por triângulo: predição salva (chunk_inference.load_prediction) nos pontos de
    quadratura (postprocess._split_points); conferido que |B|_FEMM nos mesmos pontos refaz o
    b_tri_ref do .npz.
"""
import json
from pathlib import Path

import numpy as np

from src.postprocess.figures import config as C
from src.postprocess.figures.strings import T, num

CHUNK_ROOT = C.ROOT / 'data' / 'torch' / 'data_chunks'
WIDTH = C.WIDE_IN
PANEL_H_IN = 2.55                 # altura dos painéis
GRAY = '#8a8a8a'                  # resto de Ω
B_STEP_ROUND = 0.1                # T, arredondamento da faixa de B
# μ_r (log) do mínimo (em B = b_max) ao máximo (μ_max): azul -> amarelo -> laranja -> vermelho
MU_CMAP_NODES = ((0.00, '#313695'), (0.35, '#74add1'), (0.65, '#fee090'), (0.86, '#fdae61'),
                 (0.94, '#f46d43'), (1.00, '#a50026'))
MU_CB_TICKS = (3, 10, 30, 100, 300, 1000, 2171)
N_FINE = 400001                   # malha em B para achar B* e μ_max


def bh_curve():
    from src.data_gen.motor_constants import FEMM_MATERIAL_DEFS
    from src.postprocess.saturation import FemmBH
    B, H = map(np.array, zip(*FEMM_MATERIAL_DEFS['iron_1008']['bh']))
    sat = json.loads((C.DADOS / 'saturation.json').read_text(encoding='utf-8'))['bh_curve']
    assert np.array_equal(B, sat['B_T']) and np.array_equal(H, sat['H_A_m']), 'curva B-H divergente'
    return FemmBH(B, H)


def iron_from_chunks(sample_idx):
    """μ_r cru por elemento da amostra e o máximo de |B| no ferro em todo o teste (chunks da
    FNO_BipartiteGNN) -> (mu_el, gmax, idx do máximo, n amostras, chunks lidos)."""
    import torch
    from src.data_gen.motor_constants import PERMEABILITY
    from src.postprocess.samples import samples_with_subset
    from src.postprocess.inference import find_runs
    bip_run = Path(find_runs(C.ROOT / 'data' / 'logs' / 'BLDC_138x276')[('FNO_BipartiteGNN', 'mae')])
    cfg = json.loads((bip_run / 'config.json').read_text())
    by = {}
    for name, _, idx, _ in samples_with_subset(bip_run, 'test'):
        by.setdefault(name, []).append(idx)
    gmax, gidx, mu_s, n_s = 0.0, None, None, 0
    for name, ids in by.items():
        d = torch.load(CHUNK_ROOT / cfg['dataset'] / name, map_location='cpu', weights_only=False)
        off = np.concatenate([[0], d['L'].numpy().cumsum()])
        mu = d['node_x'][:, 2].numpy()
        b = torch.linalg.norm(d['node_y'], dim=1).numpy()
        for k, idx in enumerate(ids):
            s = slice(off[k], off[k + 1])
            m = float(b[s][mu[s] == PERMEABILITY['iron_1008']].max())
            if m > gmax:
                gmax, gidx = m, idx
            if idx == sample_idx:
                mu_s = mu[s].copy()
        n_s += len(ids)
        del d
    assert mu_s is not None, f'amostra {sample_idx} fora do teste'
    return mu_s, gmax, gidx, n_s, sorted(by)


def predicted_b_tri(sample_idx, b_tri_ref):
    """|B| previsto pelo FNO_SplitGNN mae por triângulo (média nos pontos de quadratura, P1 por
    material) com a predição salva -> (b_tri, meta)."""
    import scripts.postprocess as pp
    from src.data_gen.parsers.ans_parsing import read_ans
    from src.data_gen.parsers.split_layout import parse_split_smooth
    from src.postprocess.chunk_inference import load_prediction, pred_dir
    from src.postprocess.inference import find_split_runs
    from src.postprocess.samples import parse_smooth
    run_dir = find_split_runs(C.ROOT / 'data' / 'logs' / 'BLDC_138x276')['mae']
    p = load_prediction(run_dir, sample_idx)
    assert p is not None, f'sem predição salva de {run_dir} para a amostra {sample_idx}'
    row = pp.design_rows()[sample_idx]
    path = pp.sample_path(sample_idx)
    ans = read_ans(path)
    lay = parse_smooth(path, row, with_elem=True, with_overlay=True, ans=ans)
    r_in = float(row['inner_diameter [mm]']) / 2
    r_ext = float(row['outer_diameter [mm]']) / 2
    lay['split'] = parse_split_smooth(path, r_in, r_ext, ang_1=pp.ANG_1, ang_2=pp.ANG_2,
                                      n_r=pp.N_R, n_a=pp.N_A, ans=ans)
    mm, mf, _, _ = pp._split_points(lay, p['y_base'].astype(np.float64))
    M, K = lay['mesh_quad']['mag'].shape
    b_pred, b_ref = mm.reshape(M, K).mean(1), mf.reshape(M, K).mean(1)
    chk = float(np.max(np.abs(b_ref - b_tri_ref)))
    assert chk < 1e-5, f'|B|_FEMM refeito difere do b_tri_ref salvo ({chk})'
    pz = pred_dir(run_dir) / f'sample_{sample_idx:06d}.npz'
    run = dict(arch='FNO_SplitGNN', loss='mae', run_dir=str(run_dir), epoch=int(p['meta_epoch']),
               ckpt=pz.parent.parent.name, pred=str(pz.relative_to(C.ROOT)) if pz.is_absolute() else str(pz))
    return b_pred, run, chk, [path, pz]


def mu_norm_cmap(bh, mu_max, b_max):
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    mu_min = float(bh.mu_eff(np.array([b_max]))[0])
    return (LogNorm(vmin=mu_min, vmax=mu_max),
            LinearSegmentedColormap.from_list('mu_r', list(MU_CMAP_NODES)))


def draw(bh, b_star, mu_max, b_max, z, fe, b_el):
    """Curva B-H | escala de μ_r | domínio, numa linha de largura WIDTH."""
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    from matplotlib.transforms import blended_transform_factory

    xy, tri, om = z['xy'], z['elems'], z['in_omega']
    norm, cmap = mu_norm_cmap(bh, mu_max, b_max)

    # geometria (polegadas)
    P = xy[tri[om]]
    x0, x1 = P[..., 0].min(), P[..., 0].max()
    y0, y1 = P[..., 1].min(), P[..., 1].max()
    ph = PANEL_H_IN
    pw = ph * (x1 - x0) / (y1 - y0)
    m_l, m_b, m_t = 0.02, 0.42, 0.20
    gap_dom, w_strip, gap_mu, m_r = 0.45, 0.11, 0.04, 0.42
    w_bh = WIDTH - m_l - pw - gap_dom - w_strip - gap_mu - m_r
    if w_bh < 1.4:                                    # domínio largo demais: encolhe a altura
        pw = WIDTH - m_l - gap_dom - w_strip - gap_mu - m_r - 1.4
        ph = pw * (y1 - y0) / (x1 - x0)
        w_bh = 1.4
    H_in = m_b + ph + m_t
    fig = plt.figure(figsize=(WIDTH, H_in))
    fx = lambda v: v / WIDTH
    fy = lambda v: v / H_in
    xs = gap_dom                                      # rótulos de |B| à esquerda
    gap_c = 0.10                                      # vão curva -> escala de μ_r
    w_bh_c = w_strip + gap_mu + w_bh - gap_c - w_strip
    axb = fig.add_axes([fx(xs), fy(m_b), fx(w_bh_c), fy(ph)])
    axc = fig.add_axes([fx(xs + w_bh_c + gap_c), fy(m_b), fx(w_strip), fy(ph)])
    ax = fig.add_axes([fx(xs + w_strip + gap_mu + w_bh + m_r + m_l), fy(m_b), fx(pw), fy(ph)])

    # domínio: resto de Ω em cinza, ferro por μ_r(|B|)
    other = om & ~fe
    T_o = mtri.Triangulation(xy[:, 0], xy[:, 1], tri[other])
    T_f = mtri.Triangulation(xy[:, 0], xy[:, 1], tri[fe])
    ax.tripcolor(T_o, facecolors=np.zeros(int(other.sum())), cmap=ListedColormap([GRAY]),
                 vmin=-1, vmax=1, edgecolors='face', linewidth=0.05)
    ax.tripcolor(T_f, facecolors=bh.mu_eff(b_el), cmap=cmap, norm=norm, edgecolors='face',
                 linewidth=0.05)
    ax.add_collection(LineCollection(xy[z['iface_edges']], colors='k', linewidths=0.25))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect('equal')
    ax.grid(False)
    ax.set_axis_off()

    # curva B-H colorida por μ_r(B)
    axb.set_ylim(0, b_max)
    axb.grid(False)
    axb.set_yticks(np.arange(0, b_max + 1e-9, 0.5))
    axb.yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(round(v, 2))))
    axb.set_ylabel(T('f6_B'), labelpad=2)
    tr = blended_transform_factory(axb.transAxes, axb.transData)
    bc = np.linspace(0.005, b_max, 1500)
    hc = bh.h(bc)
    pts = np.stack([hc, bc], 1)
    segs = np.stack([pts[:-1], pts[1:]], 1)
    lc = LineCollection(segs, cmap=cmap, norm=norm, linewidths=2.0, zorder=3, capstyle='round')
    lc.set_array(bh.mu_eff(0.5 * (bc[:-1] + bc[1:])))
    axb.add_collection(lc)
    axb.set_xscale('log')
    axb.set_xlim(hc[0] * 0.7, hc[-1] * 1.4)
    axb.xaxis.set_major_locator(LogLocator(base=10, numticks=10))
    axb.xaxis.set_minor_formatter(NullFormatter())
    axb.set_xlabel(T('f6_H'))
    axb.axhline(b_star, color='k', lw=0.6, ls='--', zorder=2)
    b_txt = num(b_star, '.2f').replace(',', '{,}')
    axb.text(0.97, b_star - 0.04, T('f6_mu_star').format(mu=f'{mu_max:.0f}', b=b_txt),
             transform=tr, ha='right', va='top', fontsize=C.FONT_PT)

    # escala de μ_r
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=axc)
    cb.outline.set_linewidth(0.5)
    cb.ax.grid(False)
    ticks = [t for t in MU_CB_TICKS if norm.vmin <= t <= norm.vmax * (1 + 1e-9)]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f'{t}' for t in ticks])
    cb.ax.yaxis.set_minor_formatter(NullFormatter())
    cb.ax.tick_params(axis='y', which='major', length=2.5, pad=1.5, color='k')
    cb.ax.tick_params(axis='y', which='minor', length=1.2, color='k')
    cb.set_label(r'$\mu_r$', rotation=0, labelpad=8, va='center')
    return fig, dict(size_in=[WIDTH, H_in], range_mu_r=[float(norm.vmin), float(norm.vmax)])


def compute(sample_idx=C.DISPLAY_SAMPLE):
    """Tudo o que a figura usa e registra (sem desenhar)."""
    from src.data_gen.motor_constants import MATERIAL_ID, PERMEABILITY
    bh = bh_curve()
    bf = np.linspace(1e-4, bh.B[-1], N_FINE)
    mf = bh.mu_eff(bf)
    k = int(np.nanargmax(mf))
    b_star, mu_max = float(bf[k]), float(mf[k])
    mu_el, gmax, gidx, n_s, chunks = iron_from_chunks(sample_idx)
    b_max = round(float(np.ceil(round(gmax / B_STEP_ROUND, 9)) * B_STEP_ROUND), 6)

    pz = C.DADOS / 'surface_error' / f'sample_{sample_idx:06d}_mae.npz'
    with np.load(pz) as zz:
        z = {k_: zz[k_] for k_ in zz.files}
    xy, tri = z['xy'], z['elems']
    assert len(tri) == len(mu_el), 'elementos do chunk × npz'
    fe = (mu_el == PERMEABILITY['iron_1008']) & z['in_omega']
    P = xy[tri]
    area = 0.5 * np.abs((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
                        - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))
    b_tri, run, chk, pred_inputs = predicted_b_tri(sample_idx, z['b_tri_ref'])
    b_el = b_tri[fe].astype(np.float64)
    b_ref_el = z['b_tri_ref'][fe].astype(np.float64)
    a_fe = area[fe]
    s0 = lambda b: float(bh.mu_eff(np.array([b]))[0])
    s_of = lambda b: s0(b) / mu_max - 1.0 if b <= b_star else 1.0 - s0(b) / mu_max
    info = dict(
        mu_r_definicao='secante: mu_r(B) = |B| / (mu0 * H(|B|)) (saturation.FemmBH.mu_eff); '
                       'o canal mu_r da entrada é constante (5000) e não depende de B',
        curva_bh=dict(material='iron_1008', material_id=MATERIAL_ID['iron_1008'],
                      B_T=bh.B_in.tolist(), H_A_m=bh.H_in.tolist(),
                      interpolacao='FEMM (saturation.FemmBH: Hermite cúbico, inclinações por spline '
                                   'natural; extrapolação linear acima do último ponto)',
                      n_repair=bh.n_repair),
        B_star_T=b_star, mu_max=mu_max, malha_B=dict(B_min=1e-4, B_max=float(bh.B[-1]), n=N_FINE),
        s_range=[s_of(1e-4), s_of(b_max)],
        faixa_B_T=[0.0, b_max],
        faixa_B_origem=dict(max_B_ferro_teste_T=gmax, amostra=gidx, n_amostras=n_s,
                            campo='|B| do FEMM suavizado no centróide (chunks de teste da FNO_BipartiteGNN)',
                            arredondamento_T=B_STEP_ROUND, chunks=chunks),
        campo_elemento='|B| previsto pelo FNO_SplitGNN mae (N_base, P1 por material, '
                       'postprocess._split_points), média por triângulo nos pontos de quadratura',
        max_abs_diff_ref_refeito_vs_salvo_T=chk,
        n_elem_fe_acima_da_faixa=int((b_el > b_max).sum()),
        n_elem_fe=int(fe.sum()), area_fe_mm2=float(a_fe.sum()),
        area_frac_fe_B_acima_B_star=float(a_fe[b_el > b_star].sum() / a_fe.sum()),
        area_frac_fe_B_acima_B_star_ref=float(a_fe[b_ref_el > b_star].sum() / a_fe.sum()),
        B_fe_amostra=dict(min=float(b_el.min()), max=float(b_el.max()),
                          mediana_area=float(np.interp(0.5, np.cumsum(a_fe[np.argsort(b_el)]) / a_fe.sum(),
                                                       np.sort(b_el)))),
        cor='μ_r(B) em LogNorm [mu_r_min, mu_max]; mapa azul -> amarelo -> laranja -> vermelho',
        mapa_nos=MU_CMAP_NODES,
    )
    S = dict(bh=bh, b_star=b_star, mu_max=mu_max, b_max=b_max, z=z, fe=fe, b_el=b_el)
    return S, info, run, [pz, *pred_inputs]


def make_f6(sample_idx=C.DISPLAY_SAMPLE, S=None):
    if S is None:
        S = compute(sample_idx)
    S_, info, run, inputs = S
    fig, d = draw(**S_)
    info['range_mu_r'] = d['range_mu_r']
    meta = dict(sample=sample_idx, loss='mae', sample_rule=C.DISPLAY_SAMPLE_RULE,
                runs={C.ARCH_LABEL['FNO_SplitGNN']: run},
                inputs=[str(p) for p in inputs] + [str(C.DADOS / 'saturation.json')],
                params=dict(font_pt=C.FONT_PT, width_in=d['size_in'][0], height_in=d['size_in'][1],
                            **info))
    return fig, meta


FIGURES = {
    'F6': dict(name='permeabilidade_ferro', make=make_f6, font=C.FONT_PT, tight=False),
}
