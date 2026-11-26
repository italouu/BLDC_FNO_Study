"""
F9 representacoes_entrada: a mesma janela da amostra de exibição nas 4 representações de
entrada, 2×2, com o rótulo (a)–(d) abaixo de cada painel:
  (a) FNO2d          grade polar (x_hw): contorno de cada célula na cor do material dela;
  (b) FNO_GNN        grafo de vértices (node_x, edge_index);
  (c) FNO_Bipartite  layout da FNO_BipartiteGNN: elementos (node_x) + vértices sem material (elem_x),
                     arestas duais e cruzadas;
  (d) FNO_SplitGNN   N_aux (node_x) + cópias de vértice por material (elem_x), Edge_dual e
                     Edge_aux; as cópias de um mesmo vértice são deslocadas de COPY_SHIFT na
                     direção do centróide médio dos elementos do seu material.
Fundo: material de cada elemento em tom fraco; malha do FEMM em cinza.

O material de cada marcador vem das features de entrada do próprio layout (μ_r e M);
conferência contra as classes refeitas do .ans (elem_mat, node_mat, elemento que contém o
centro do pixel) registrada no <nome>.json.

Sem títulos acima dos painéis. Fontes em pt do desenho: a figura entra no artigo escalada
(CAPTION_PT 12 × 0,6 ≈ 7,2 pt).
"""
import numpy as np

from src.data_gen.motor_constants import MATERIAL_ID, PERMEABILITY
from src.postprocess.figures import config as C
from src.postprocess.figures.strings import T

WIDTH = C.WIDE_IN
# Janela: flanco do dente dentro da ranhura (interface ferro/cobre, longe das quinas),
# r = 34,1 mm, θ = 58,0°: malha grossa e ~180 células da grade na janela.
DEFAULT_CENTER = (18.07, 28.94)
DEFAULT_SIDE_MM = 2.5
COPY_SHIFT = 0.20                 # (d): fração da distância vértice → centróide médio do material

# classes de material: (nome nos dados, cor Okabe–Ito, chave do texto da legenda)
CLASSES = {
    'ferro': ('Ferro', '#0072B2', 'mat_iron'),
    'ar': ('Ar', '#BFE3F6', 'mat_air'),
    'cobre': ('Cobre', '#E69F00', 'mat_copper'),
    'ima+': (r'Ímã ($M>0$)', '#009E73', 'mat_mag_pos'),
    'ima-': (r'Ímã ($M<0$)', '#8FD3BC', 'mat_mag_neg'),
}
CLS_ORDER = list(CLASSES)
MESH_COLOR, MESH_LW = '0.62', 0.6                           # malha: cinza médio, fina
GRAPH_EDGE_COLOR, GRAPH_EDGE_LW = '0.15', 1.2               # grafo: quase preto, sólida
CROSS_EDGE_COLOR, CROSS_EDGE_LW = '0.45', 1.1               # vértice–elemento: cinza, tracejada
CROSS_EDGE_LS = (0, (3, 2))
CELL_INSET, CELL_LW = 0.10, 0.7      # (a): recuo do contorno da célula (fração) e espessura
FAINT = {'ferro': '#E9F2F9', 'ar': '#F5FAFD', 'cobre': '#FFF8E3', 'ima+': '#E8F6F1', 'ima-': '#F2FAF7'}
NEUTRAL_FACE, NEUTRAL_EDGE = 'white', '0.55'
# nós: elemento = disco cheio; vértice / cópia = anel; diâmetros em fração do lado da janela
D_ELEM_FRAC, D_VERT_FRAC = 0.040, 0.046
RING_LW, RING_LW_NEUTRAL, DISC_EDGE_LW = 1.8, 0.9, 0.4
TITLES = ('f9_title_grid', 'f9_title_mesh', 'f9_title_bip', 'f9_title_split')
CAPTION_PT = 12                   # rótulo (a)–(d) abaixo de cada painel
LEGEND_PT = 11


# --------------------------------------------------------------------------------------------
# classes de material a partir das features (μ_r, M) e do .ans
# --------------------------------------------------------------------------------------------
def cls_from_features(mu, M):
    """Classe de cada entrada a partir de μ_r e M (features de entrada): índice em CLS_ORDER."""
    mu, M = np.asarray(mu, np.float64), np.asarray(M, np.float64)
    out = np.full(mu.shape, -1, np.int64)
    out[mu > 100] = CLS_ORDER.index('ferro')
    out[np.isclose(mu, PERMEABILITY['vacuum'], atol=1e-5)] = CLS_ORDER.index('ar')
    out[np.isclose(mu, PERMEABILITY['copper'], atol=1e-5)] = CLS_ORDER.index('cobre')
    mag = np.isclose(mu, PERMEABILITY['N35p'], atol=1e-4)
    out[mag & (M > 0)] = CLS_ORDER.index('ima+')
    out[mag & (M <= 0)] = CLS_ORDER.index('ima-')
    return out


def cls_from_mat(mat_id, M):
    """Mesma classe a partir do material_id do .ans (MATERIAL_ID) e do sinal de M."""
    inv = {MATERIAL_ID['iron_1008']: 'ferro', MATERIAL_ID['vacuum']: 'ar',
           MATERIAL_ID['copper']: 'cobre'}
    mat_id, M = np.asarray(mat_id), np.asarray(M, np.float64)
    out = np.array([CLS_ORDER.index(inv[m]) if m in inv else -1 for m in mat_id], np.int64)
    mag = mat_id == MATERIAL_ID['N35p']
    out[mag & (M > 0)] = CLS_ORDER.index('ima+')
    out[mag & (M <= 0)] = CLS_ORDER.index('ima-')
    return out


# --------------------------------------------------------------------------------------------
# dados (1 amostra)
# --------------------------------------------------------------------------------------------
def load_layouts(sample_idx):
    """Layouts de entrada da amostra (os mesmos dos datasets): grade, vértices, FNO_BipartiteGNN e Split,
    mais malha (xy, tri) e os materiais do .ans para a conferência."""
    from scripts.postprocess import design_rows, sample_path
    from src.data_gen.parsers.ans_parsing import read_ans
    from src.data_gen.parsers.split_layout import parse_split_smooth
    from src.postprocess.samples import ANG_1, ANG_2, N_A, N_R, parse_smooth
    row = design_rows()[sample_idx]
    p = sample_path(sample_idx)
    ans = read_ans(p)
    lay = parse_smooth(p, row, with_elem=True, ans=ans)
    r_in = float(row['inner_diameter [mm]']) / 2
    r_ext = float(row['outer_diameter [mm]']) / 2
    split = parse_split_smooth(p, r_in, r_ext, ang_1=ANG_1, ang_2=ANG_2, n_r=N_R, n_a=N_A, ans=ans)
    xy = np.stack([ans.mesh.x, ans.mesh.y], axis=1).astype(np.float64)
    return dict(sample_idx=sample_idx, row=row, xy=xy, tri=lay['tri'], cent=xy[lay['tri']].mean(1),
                elem_mat=lay['elem_mat'], node_mat=lay['node_mat'], vertex=lay['vertex'],
                elem=lay['elem'], split=split, r_in=r_in, r_ext=r_ext, path=p)


def build(L, box):
    """Tudo o que é desenhado, com as classes vindas das features, e a conferência."""
    from matplotlib.tri import Triangulation
    from src.postprocess.metrics import _cell_corners
    from src.postprocess.regions import interface_edges
    from src.postprocess.samples import ANG_1, ANG_2, N_A, N_R
    xy, tri, cent = L['xy'], L['tri'], L['cent']
    x0, x1, y0, y1 = box
    M_el = L['elem']['node_x'][:, 3].astype(np.float64)         # M do elemento (FNO_BipartiteGNN: col 3)

    def inside(P, m=0.0):
        return (P[:, 0] >= x0 - m) & (P[:, 0] <= x1 + m) & (P[:, 1] >= y0 - m) & (P[:, 1] <= y1 + m)

    side = max(x1 - x0, y1 - y0)
    mg = 0.25 * side                                           # margem: o que cruza a borda
    chk = {}

    # (a) grade: x_hw [3,H,W] = μ_r, M, J; cantos retos (_cell_corners), row-major (r, θ)
    xh = L['vertex']['x_hw']
    cells = _cell_corners(L['r_in'], L['r_ext'], np.deg2rad(ANG_1), np.deg2rad(ANG_2), N_R, N_A)
    cc = cells.mean(1)
    sel_c = np.flatnonzero(inside(cc, mg + 0.4))               # + ~1 célula (Δθ·r ≈ 0,29 mm)
    c_cls = cls_from_features(xh[0].ravel()[sel_c], xh[1].ravel()[sel_c])
    # conferência: elemento que contém o centro do pixel (centro polar, como _grid_polar_xy)
    H, W = N_R, N_A
    ii, jj = np.unravel_index(sel_c, (H, W))
    rr = L['r_in'] + (ii + 0.5) * (L['r_ext'] - L['r_in']) / H
    aa = np.deg2rad(ANG_1 + (jj + 0.5) * (ANG_2 - ANG_1) / W)
    t = Triangulation(xy[:, 0], xy[:, 1], tri).get_trifinder()(rr * np.cos(aa), rr * np.sin(aa))
    ok_t = t >= 0
    ref = cls_from_mat(L['elem_mat'][t[ok_t]], M_el[t[ok_t]])
    chk['a_grade'] = dict(n=int(ok_t.sum()), n_diff=int((ref != c_cls[ok_t]).sum()),
                          n_fora_malha=int((~ok_t).sum()),
                          regra='classe(μ_r, M de x_hw) × classe(elem_mat, M) do elemento que '
                                'contém o centro polar do pixel')

    # (b) vértices: node_x = μ_r, M, área dual, r_base, c_base, J
    nx = L['vertex']['node_x']
    v_cls_all = cls_from_features(nx[:, 0], nx[:, 1])
    ref_v = cls_from_mat(L['node_mat'], nx[:, 1])
    chk['b_vertices'] = dict(n=int(len(nx)), n_diff=int((ref_v != v_cls_all).sum()),
                             regra='classe(μ_r, M de node_x) × node_mat (prioridade do .ans)')
    ei = L['vertex']['edge_index']
    e_b = np.unique(np.sort(ei.T, axis=1), axis=0)
    e_b = e_b[np.linalg.norm(xy[e_b[:, 0]] - xy[e_b[:, 1]], axis=1) > 0]   # tira o wrap (d = 0)

    # (c) FNO_BipartiteGNN: node_x = r_base, c_base, μ_r, M, área, J (elementos); elem_x = vértices (só posição)
    enx = L['elem']['node_x']
    e_cls_all = cls_from_features(enx[:, 2], enx[:, 3])
    ref_e = cls_from_mat(L['elem_mat'], enx[:, 3])
    chk['c_elem'] = dict(n=int(len(enx)), n_diff=int((ref_e != e_cls_all).sum()),
                         elem_x_cols=int(L['elem']['elem_x'].shape[1]),
                         regra='classe(μ_r, M de node_x da FNO_BipartiteGNN) × elem_mat; elem_x (vértices) '
                               'só tem r_base, c_base: sem material')
    de = np.unique(np.sort(L['elem']['edge_index'].T, axis=1), axis=0)
    cr_c = L['elem']['cross_edge_index'].T                     # [3M, 2]: vértice, elemento

    # (d) Split: node_x = r, c, sin, cos, μ_r, M, J (N_aux); elem_x idem (N_base)
    sp = L['split']
    s_aux = cls_from_features(sp['node_x'][:, 4], sp['node_x'][:, 5])
    s_cp = cls_from_features(sp['elem_x'][:, 4], sp['elem_x'][:, 5])
    ce = sp['cross_edge_index']                                # linha 0 = cópia, 1 = elemento
    Mt = len(tri)
    assert np.array_equal(ce[1].reshape(Mt, 3), np.repeat(np.arange(Mt)[:, None], 3, 1))
    copy_of = ce[0].reshape(Mt, 3)                             # cópia do canto j do elemento e
    K = len(sp['elem_x'])
    copy_v = np.full(K, -1, np.int64)
    copy_v[copy_of.ravel()] = tri.ravel()                      # vértice original da cópia
    # média dos centróides dos elementos ligados a cada cópia (= elementos do seu material)
    nb = np.bincount(copy_of.ravel(), minlength=K)
    mc = np.stack([np.bincount(copy_of.ravel(), np.repeat(cent[:, k], 3), minlength=K)
                   for k in (0, 1)], 1) / np.maximum(nb, 1)[:, None]
    n_cp_v = np.bincount(copy_v, minlength=len(xy))
    multi = n_cp_v[copy_v] > 1
    pos_cp = xy[copy_v].copy()
    pos_cp[multi] += COPY_SHIFT * (mc[multi] - xy[copy_v][multi])
    ref_cp = cls_from_mat(L['elem_mat'][np.arange(Mt).repeat(3)], M_el[np.arange(Mt).repeat(3)])
    d_cp = int((s_cp[copy_of.ravel()] != ref_cp).sum())
    chk['d_split'] = dict(
        n_aux=int(len(s_aux)), n_aux_diff=int((s_aux != ref_e).sum()),
        n_edge_aux=int(copy_of.size), n_edge_aux_diff=d_cp,
        n_aux_vs_elem_layout_diff=int((s_aux != e_cls_all).sum()),
        regra='classe(μ_r, M de node_x do Split) × elem_mat; classe da cópia (elem_x) × '
              'classe do elemento de cada Edge_aux (a cópia é a do material do elemento)')

    # seleção na janela (com margem, para o que cruza a borda)
    vin = np.flatnonzero(inside(xy, mg))
    ein = np.flatnonzero(inside(cent, mg))
    seg_in = lambda A, B: inside(A, mg) | inside(B, mg)
    mesh_e = np.unique(np.sort(np.concatenate([tri[ein][:, [0, 1]], tri[ein][:, [1, 2]],
                                               tri[ein][:, [2, 0]]]), axis=1), axis=0)
    e_cls_mat = cls_from_mat(L['elem_mat'], M_el)
    eb = e_b[seg_in(xy[e_b[:, 0]], xy[e_b[:, 1]])]
    dd = de[seg_in(cent[de[:, 0]], cent[de[:, 1]])]
    crc = cr_c[seg_in(xy[cr_c[:, 0]], cent[cr_c[:, 1]])]
    cps = np.flatnonzero(inside(pos_cp, mg))
    ea = np.stack([copy_of.ravel(), np.arange(Mt).repeat(3)], 1)
    ea = ea[seg_in(pos_cp[ea[:, 0]], cent[ea[:, 1]])]

    # contagens dentro da janela exata
    vin0, ein0 = inside(xy), inside(cent)
    mid = lambda A, B: inside(0.5 * (A + B))
    v_iface = np.zeros(len(xy), bool)
    v_iface[interface_edges(tri, e_cls_mat).ravel()] = True
    nv = n_cp_v[vin0]
    counts = dict(
        a_celulas=int(inside(cc).sum()),
        a_celulas_por_classe={CLASSES[CLS_ORDER[k]][0]: int(v) for k, v in
                              zip(*np.unique(cls_from_features(xh[0].ravel()[inside(cc)],
                                                               xh[1].ravel()[inside(cc)]),
                                             return_counts=True))},
        b_nos=int(vin0.sum()), b_nos_interface=int((vin0 & v_iface).sum()),
        b_arestas=int(mid(xy[e_b[:, 0]], xy[e_b[:, 1]]).sum()),
        c_nos_elemento=int(ein0.sum()), c_vertices_aux=int(vin0.sum()),
        c_arestas_duais=int(mid(cent[de[:, 0]], cent[de[:, 1]]).sum()),
        c_arestas_cruzadas=int(mid(xy[cr_c[:, 0]], cent[cr_c[:, 1]]).sum()),
        d_n_aux=int(ein0.sum()), d_copias=int(inside(xy[copy_v]).sum()),
        d_vertices_1_copia=int((nv == 1).sum()), d_vertices_2_copias=int((nv == 2).sum()),
        d_vertices_3_copias=int((nv == 3).sum()), d_vertices_4plus=int((nv >= 4).sum()),
        d_edge_dual=int(mid(cent[de[:, 0]], cent[de[:, 1]]).sum()),
        d_edge_aux=int(mid(xy[copy_v[copy_of.ravel()]], cent[np.arange(Mt).repeat(3)]).sum()),
        malha_triangulos=int(ein0.sum()),
    )
    present = sorted({CLASSES[CLS_ORDER[k]][0] for k in e_cls_mat[ein0] if k >= 0})
    return dict(box=box, cells=cells[sel_c], tri_poly=xy[tri[ein]], tri_cls=e_cls_all[ein],
                c_cls=c_cls, mesh_seg=xy[mesh_e],
                v_xy=xy[vin], v_cls=v_cls_all[vin], b_seg=xy[eb],
                e_xy=cent[ein], e_cls=e_cls_all[ein], d_seg=cent[dd],
                c_seg=np.stack([xy[crc[:, 0]], cent[crc[:, 1]]], 1),
                cp_xy=pos_cp[cps], cp_cls=s_cp[cps],
                ea_seg=np.stack([pos_cp[ea[:, 0]], cent[ea[:, 1]]], 1),
                n_aux_xy=cent[ein], n_aux_cls=s_aux[ein],
                check=chk, counts=counts, materiais=present)


# --------------------------------------------------------------------------------------------
# figura
# --------------------------------------------------------------------------------------------
def _style_ax(ax, box):
    x0, x1, y0, y1 = box
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5)


def render(F):
    """Painéis 2×2 + legenda única (materiais | nós | arestas) -> (fig, tamanho [in])."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    col = np.array([plt.matplotlib.colors.to_rgba(CLASSES[k][1]) for k in CLS_ORDER])
    box = F['box']
    side = box[1] - box[0]
    nr, nc = 2, 2
    gap, h_t, h_leg = 0.08, 0.02, 0.82
    pw = (WIDTH - (nc - 1) * gap - 0.04) / nc
    ph = pw * (box[3] - box[2]) / side
    h_lab = 0.25                                               # rótulo (a)–(d) abaixo
    H = nr * (h_t + ph + h_lab) + h_leg
    pt_mm = pw * 72 / side                                     # pt por mm
    s_v = (D_VERT_FRAC * side * pt_mm) ** 2                    # anel (vértice / cópia)
    s_e = (D_ELEM_FRAC * side * pt_mm) ** 2                    # disco (elemento)
    ring = dict(s=s_v, marker='o', facecolors='white', linewidths=RING_LW, zorder=5)
    disc = dict(s=s_e, marker='o', edgecolors='k', linewidths=DISC_EDGE_LW, zorder=4)
    fig = plt.figure(figsize=(WIDTH, H))
    axs = []
    for k in range(4):
        i, j = divmod(k, nc)
        left = 0.02 + j * (pw + gap)
        bottom = H - (i + 1) * (h_t + ph + h_lab) + h_lab
        ax = fig.add_axes([left / WIDTH, bottom / H, pw / WIDTH, ph / H])
        _style_ax(ax, box)
        ax.add_collection(LineCollection(F['mesh_seg'], colors=MESH_COLOR, linewidths=MESH_LW,
                                         zorder=1))
        ax.text(0.5, -0.02, f'({"abcd"[k]}) {T(TITLES[k])}', fontsize=CAPTION_PT,
                transform=ax.transAxes, ha='center', va='top')
        axs.append(ax)
    a, b, c, d = axs
    # (a) cada célula só com o contorno na cor do SEU material (x_hw), recuado (CELL_INSET)
    cc = F['cells'].mean(1, keepdims=True)
    inset = cc + (1 - CELL_INSET) * (F['cells'] - cc)
    a.add_collection(PolyCollection(inset, facecolors='none', edgecolors=col[F['c_cls']],
                                    linewidths=CELL_LW, zorder=2))
    # fundo: região de cada material, em tom muito fraco
    faint = np.array([plt.matplotlib.colors.to_rgba(FAINT[k]) for k in CLS_ORDER])
    for ax in (a, b, c, d):
        fc = faint[F['tri_cls']]
        ax.add_collection(PolyCollection(F['tri_poly'], facecolors=fc, edgecolors=fc,
                                         linewidths=0.3, zorder=0))
    dash = dict(colors=CROSS_EDGE_COLOR, linewidths=CROSS_EDGE_LW, linestyles=CROSS_EDGE_LS, zorder=2)
    solid = dict(colors=GRAPH_EDGE_COLOR, linewidths=GRAPH_EDGE_LW, zorder=2)
    # (b) grafo de vértices
    b.add_collection(LineCollection(F['b_seg'], **solid))
    b.scatter(*F['v_xy'].T, edgecolors=col[F['v_cls']], **ring)
    # (c) FNO_BipartiteGNN: duais (sólidas) + cruzadas (tracejadas) + vértices sem material + elementos
    c.add_collection(LineCollection(F['c_seg'], **dash))
    c.add_collection(LineCollection(F['d_seg'], **solid))
    c.scatter(*F['v_xy'].T, s=s_v, marker='o', facecolors=NEUTRAL_FACE, edgecolors=NEUTRAL_EDGE,
              linewidths=RING_LW_NEUTRAL, zorder=5)
    c.scatter(*F['e_xy'].T, c=col[F['e_cls']], **disc)
    # (d) Split: Edge_dual (sólidas) + Edge_aux (tracejadas) + cópias (anéis) + N_aux (discos)
    d.add_collection(LineCollection(F['ea_seg'], **dash))
    d.add_collection(LineCollection(F['d_seg'], **solid))
    d.scatter(*F['cp_xy'].T, edgecolors=col[F['cp_cls']], **ring)
    d.scatter(*F['n_aux_xy'].T, c=col[F['n_aux_cls']], **disc)
    # legenda única em 3 colunas: materiais | nós | arestas (preenchida por coluna)
    present = [k for k in CLS_ORDER if CLASSES[k][0] in F['materiais']]
    blank = Patch(fc='none', ec='none', label=' ')
    c1 = [Patch(fc=CLASSES[k][1], ec='none', label=T(CLASSES[k][2])) for k in present]
    ms_l = 9.5
    c2 = [Patch(fc='none', ec='0.45', lw=1.0, label=T('f9_cell')),
          Line2D([], [], ls='', marker='o', ms=ms_l, mfc='white', mec='0.45', mew=RING_LW,
                 label=T('f9_vertex')),
          Line2D([], [], ls='', marker='o', ms=ms_l * 0.9, mfc='0.55', mec='0.3', mew=DISC_EDGE_LW,
                 label=T('f9_elem'))]
    c3 = [Line2D([], [], color=MESH_COLOR, lw=1.0, label=T('f9_mesh_edge')),
          Line2D([], [], color=GRAPH_EDGE_COLOR, lw=GRAPH_EDGE_LW, label=T('f9_ee_edge')),
          Line2D([], [], color=CROSS_EDGE_COLOR, lw=CROSS_EDGE_LW, ls=CROSS_EDGE_LS,
                 label=T('f9_ve_edge'))]
    n = max(len(c1), len(c2), len(c3))
    pad = lambda cl: cl + [blank] * (n - len(cl))
    fig.legend(handles=pad(c1) + pad(c2) + pad(c3), loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=3.0, fontsize=LEGEND_PT,
               borderaxespad=0.2)
    return fig, [WIDTH, H]


def compute(sample_idx=C.DISPLAY_SAMPLE, center=DEFAULT_CENTER, side=DEFAULT_SIDE_MM):
    L = load_layouts(sample_idx)
    cx, cy = center
    box = (cx - side / 2, cx + side / 2, cy - side / 2, cy + side / 2)
    return L, build(L, box)


def make_f9(sample_idx=C.DISPLAY_SAMPLE, center=DEFAULT_CENTER, side=DEFAULT_SIDE_MM, S=None):
    L, F = S if S is not None else compute(sample_idx, center, side)
    fig, size = render(F)
    cx, cy = center
    meta = dict(
        sample=sample_idx, sample_rule=C.DISPLAY_SAMPLE_RULE, inputs=[str(L['path'])],
        params=dict(
            janela=dict(cx=cx, cy=cy, lado_mm=side, r_mm=float(np.hypot(cx, cy)),
                        theta_deg=float(np.degrees(np.arctan2(cy, cx))), box=list(F['box'])),
            materiais=F['materiais'], contagens=F['counts'],
            deslocamento_d=dict(fracao=COPY_SHIFT,
                                regra='cópia = vértice + f·(centróide médio dos elementos do '
                                      'material da cópia − vértice), só em vértices com 2+ '
                                      'cópias; cópias únicas no vértice'),
            conferencia_material_features=F['check'],
            cores={CLASSES[k][0]: CLASSES[k][1] for k in CLS_ORDER},
            font_pt=dict(base=C.FONT_PT, rotulo=CAPTION_PT, legenda=LEGEND_PT),
            width_in=size[0], height_in=size[1]))
    return fig, meta


FIGURES = {
    'F9': dict(name='representacoes_entrada', make=make_f9, font=C.FONT_PT, tight=False),
}
