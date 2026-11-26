"""
Geometria e erros das janelas de zoom do F5 (erro_zoom_regioes_fino): janelas padrão, região
pintada por linha, erros nos pontos de avaliação (compute_errors, com as funções do
regions/surface), polígonos por arch recortados pela forma exata da região e o painel do
domínio com o retângulo da janela.

O desenho da figura fica em f5_erro_zoom.render.
"""
import numpy as np
from scripts.postprocess import REGIONS_D_MM, _regions_runs, _regions_sample, _split_points, _surface_points, design_rows, predict, predict_split, regions_setup, sample_path, to_torch_sample
from src.postprocess.metrics import _cell_corners, surface_error_per_triangle
from src.postprocess.samples import ANG_1, ANG_2, N_A, N_R

# região pintada em cada linha (o resto da janela fica cinza): código de regions.BANDS
# (0 quinas, 1 fronteira sem quinas, 2 interior) ou 'entreferro' (ar entre estator e rotor)
ROW_REGION = {'Quina': 0, 'Interface': 1, 'Entreferro': 'entreferro'}
# Janelas (centro x, y [mm], lado [mm]), escolhidas na geometria da #2184 (em polar):
#   Quina      -> canto da sapata do dente na abertura da ranhura: r = 38,614 mm (raio externo
#                 do estator), θ = 59,16°;
#   Interface  -> abertura da ranhura entre dois dentes (pontas em 49,16° e 50,84°, de
#                 r = 37,514 a 38,614 mm) e um pouco das pontas dos dentes: r = 38,0 mm, θ = 50,0°
#                 [antes: face ímã–coroa do rotor, r = 42,175 mm, θ = 49,63° -- (27.33, 32.13)];
#   Entreferro -> meio do entreferro (38,614–39,925 mm), r = 39,27 mm, θ = 90°: faixa quase
#                 horizontal, janela maior (ENTREFERRO_SIDE_MM) com dentes embaixo e ímãs em cima
#                 [antes: θ = 66,0°, lado igual às outras -- (15.97, 35.88)].
WINDOW_SIDE_MM = 4.5
ENTREFERRO_SIDE_MM = 8.0          # janela do entreferro maior (faixa horizontal em θ = 90°)
DEFAULT_WINDOWS = {
    'Quina': (19.79, 33.16, WINDOW_SIDE_MM),
    'Interface': (24.43, 29.11, WINDOW_SIDE_MM),
    'Entreferro': (0.0, 39.27, ENTREFERRO_SIDE_MM),
}


# --------------------------------------------------------------------------------------------
# dados (1 amostra)
# --------------------------------------------------------------------------------------------
def compute_errors(sample_idx, loss='mae', d=None, runs=None, points=None):
    """Layout + Ω + Γ da amostra (_regions_sample) e, para cada arch do artigo, o erro
    e = | |B|_mod − |B|_FEMM | nos pontos de avaliação das métricas (mesmas funções do
    regions_add_run); código da região (regions.BANDS, no d dado) de cada ponto e os
    triângulos do entreferro.
    runs/points (opcionais, juntos): {chave: dict(arch, run_dir, epoch)} e
    points(arch, run, lay) -> (|B|_mod, |B|_FEMM, peso, triângulo, conjunto) no lugar da
    inferência (ex.: predições salvas, src.postprocess.figures.data.saved_points). Sem eles:
    _regions_runs() + predict/predict_split, como antes."""
    d = REGIONS_D_MM[0] if d is None else float(d)
    d_list, edges, _ = regions_setup(d_list=[d])
    di = d_list.index(d)
    row = design_rows()[sample_idx]
    lay = _regions_sample(sample_path(sample_idx), row, 30.0, edges, d_list)
    M, K = lay['mesh_quad']['mag'].shape
    if runs is None:
        runs = {k: r for k, r in _regions_runs().items() if r['loss'] == loss}
    ts = to_torch_sample(lay) if points is None else None
    E = {}
    for r in runs.values():
        a = r['arch']
        if points is not None:
            mm, mf, w, t_idx, ps = points(a, r, lay)
        elif a == 'FNO_SplitGNN':
            _, y_base = predict_split(r['model'], r['normalizer'], lay['split'])
            mm, mf, w, ps = _split_points(lay, y_base)
            t_idx = np.repeat(np.arange(M), K)
        else:
            out_hw, yn = predict(a, r['model'], r['normalizer'], ts)
            mm, mf, w, t_idx, ps = _surface_points(a, lay, out_hw, yn, with_set=True)
        e = np.abs(np.asarray(mm, np.float64) - mf)
        E[a] = dict(e=e, w=np.asarray(w, np.float64), t=np.asarray(t_idx), pset=ps,
                    e_tri=surface_error_per_triangle(M, t_idx, mm, mf, w),
                    run=r['run_dir'], epoch=r['epoch'])
    r_in = float(row['inner_diameter [mm]']) / 2
    r_ext = float(row['outer_diameter [mm]']) / 2
    cells = _cell_corners(r_in, r_ext, np.deg2rad(ANG_1), np.deg2rad(ANG_2), N_R, N_A)
    code = {}
    for ps, bp in lay['bands'].items():                 # -1 = fora de Ω
        c = np.full(len(bp['keep']), -1, np.int8)
        c[bp['keep']] = bp['reg'][di]
        code[ps] = c
    from src.data_gen.motor_constants import MATERIAL_ID
    xy, tri = lay['xy'], lay['tri']
    rc = np.hypot(*xy[tri].mean(1).T)
    r_so = float(row['stator_outer_diameter [mm]']) / 2
    r_ri = float(row['rotor_inner_diameter [mm]']) / 2
    gap_tri = (lay['elem_mat'] == MATERIAL_ID['vacuum']) & (rc > r_so) & (rc < r_ri)
    return dict(sample_idx=sample_idx, loss=loss, row=row, xy=xy, tri=tri, d=d,
                in_omega=lay['in_omega'], iface=lay['iface'], corners=lay['corners'],
                elem_mat=lay['elem_mat'], bary=lay['mesh_quad']['bary'].astype(np.float64),
                K=K, cell=lay['overlay']['cell'], cells=cells, E=E, code=code, gap_tri=gap_tri,
                vac_tri=lay['elem_mat'] == MATERIAL_ID['vacuum'], r_so=r_so, r_ri=r_ri)


def _tris_in_window(xy, tri, box):
    x0, x1, y0, y1 = box
    P = xy[tri]
    return np.flatnonzero((P[..., 0].min(1) <= x1) & (P[..., 0].max(1) >= x0)
                          & (P[..., 1].min(1) <= y1) & (P[..., 1].max(1) >= y0))


def region_zone(D, region, box):
    """Forma exata da região na janela (shapely), recortada por Ω: os mesmos conjuntos que o
    regions usa para classificar cada ponto (distância euclidiana exata, d = D['d']):
      0 quinas               = {dist(x, 𝒱_c) <= d}           (discos nas quinas)
      1 fronteira sem quinas = {dist(x, Γ) <= d} − quinas      (faixa nas interfaces)
      2 interior             = resto
      'entreferro'           = anel r_so <= r <= r_ri (raio externo do estator, interno do
                               rotor) ∩ ar."""
    import shapely
    xy, tri, d = D['xy'], D['tri'], D['d']
    x0, x1, y0, y1 = box
    m = 2 * d
    win = shapely.box(x0 - m, y0 - m, x1 + m, y1 + m)
    tw = _tris_in_window(xy, tri, (x0 - m, x1 + m, y0 - m, y1 + m))
    omega = shapely.union_all(shapely.polygons(xy[tri[tw[D['in_omega'][tw]]]]))
    if region == 'entreferro':
        o = shapely.Point(0.0, 0.0)
        ring = shapely.difference(o.buffer(D['r_ri'], quad_segs=512), o.buffer(D['r_so'], quad_segs=512))
        air = shapely.union_all(shapely.polygons(xy[tri[tw[D['vac_tri'][tw]]]]))
        return shapely.intersection(shapely.intersection(ring, air), omega)
    C = xy[D['corners']]
    C = C[(C[:, 0] >= x0 - 2 * m) & (C[:, 0] <= x1 + 2 * m) & (C[:, 1] >= y0 - 2 * m) & (C[:, 1] <= y1 + 2 * m)]
    Q = shapely.union_all(shapely.buffer(shapely.points(C), d, quad_segs=32)) if len(C) else shapely.Polygon()
    S = xy[D['iface']]
    near = ((S[..., 0].min(1) <= x1 + 2 * m) & (S[..., 0].max(1) >= x0 - 2 * m)
            & (S[..., 1].min(1) <= y1 + 2 * m) & (S[..., 1].max(1) >= y0 - 2 * m))
    F = shapely.union_all(shapely.buffer(shapely.linestrings(S[near]), d, quad_segs=32))
    z = {0: Q, 1: shapely.difference(F, Q), 2: shapely.difference(win, F)}[region]
    return shapely.intersection(shapely.intersection(z, omega), win)


def _poly_path(g):
    """Path do matplotlib de um Polygon do shapely (com furos)."""
    from matplotlib.path import Path
    verts, codes = [], []
    for ring in (g.exterior, *g.interiors):
        c = np.asarray(ring.coords)
        verts.append(c)
        codes.append([Path.MOVETO] + [Path.LINETO] * (len(c) - 2) + [Path.CLOSEPOLY])
    return Path(np.concatenate(verts), np.concatenate(codes))


def panel_polys(D, arch, box, fine, m, zone):
    """O que é pintado na janela: (paths [lista de Path], valor [G], True [G], área recortada).
    Polígonos: triângulo (normal), pedaço célula ∩ triângulo (FNO2d fino) ou subtriângulo da
    quadratura (P1 e Bipartite no fino: 16 por triângulo, 3 pontos médios cada). Cada polígono
    é recortado pela forma exata da região (zone, region_zone) e só a parte de dentro é
    pintada. Valor = Σ e·w / Σ w dos pontos da região no polígono (m [Q] bool); se nenhum
    ponto do polígono cai na região (lasca na borda), a média de todos os seus pontos."""
    import shapely
    xy, tri = D['xy'], D['tri']
    ex = D['E'][arch]
    tw = _tris_in_window(xy, tri, box)                       # ordenado (flatnonzero)
    sel = np.flatnonzero(np.isin(ex['t'], tw))
    t, e, w, mr = ex['t'][sel], ex['e'][sel], ex['w'][sel], m[sel]
    if not fine:
        grp, geoms, G = np.searchsorted(tw, t), shapely.polygons(xy[tri[tw]]), len(tw)
    elif ex['pset'] == 'overlay':                            # FNO2d: pedaços célula ∩ triângulo
        nc = len(D['cells'])
        key, grp = np.unique(t.astype(np.int64) * nc + D['cell'][sel], return_inverse=True)
        tu, cu = key // nc, key % nc
        geoms = shapely.intersection(shapely.polygons(xy[tri[tu]]), shapely.polygons(D['cells'][cu]))
        area = shapely.area(geoms)
        D.setdefault('_piece_check', []).append(
            float(np.max(np.abs(area - np.bincount(grp, w)) / area)))
        G = len(key)
    else:                                                    # P1 e Bipartite: 16 subtriângulos
        K, bary = D['K'], D['bary']
        grp = np.searchsorted(tw, sel // K) * (K // 3) + (sel % K) // 3
        mid = np.einsum('kj,tjd->tkd', bary, xy[tri[tw]]).reshape(len(tw), K // 3, 3, 2)
        m01, m12, m20 = mid[:, :, 0], mid[:, :, 1], mid[:, :, 2]
        V = np.stack([m01 + m20 - m12, m01 + m12 - m20, m12 + m20 - m01], axis=2)   # vértices
        geoms, G = shapely.polygons(V.reshape(-1, 3, 2)), len(tw) * (K // 3)
    den = np.bincount(grp, w, minlength=G)
    num = np.bincount(grp, e * w, minlength=G)
    den_r = np.bincount(grp, w * mr, minlength=G)
    num_r = np.bincount(grp, e * w * mr, minlength=G)
    val = np.where(den_r > 0, num_r / np.where(den_r > 0, den_r, 1), num / np.where(den > 0, den, 1))
    shapely.prepare(zone)
    hit = np.flatnonzero(shapely.intersects(geoms, zone) & (den > 0))
    clip = shapely.intersection(geoms[hit], zone)
    paths, vals, a_tot = [], [], 0.0
    for g, v in zip(clip, val[hit]):
        for part in shapely.get_parts(g):
            if shapely.get_type_id(part) == 3 and part.area > 0:
                paths.append(_poly_path(part))
                vals.append(v)
                a_tot += part.area
    vals = np.asarray(vals)
    return paths, vals, np.ones(len(vals), bool), a_tot


def row_mask(D, arch, region):
    """Pontos de avaliação da arch na região: int = código de regions.BANDS para o d da
    figura (0 quinas, 1 fronteira sem quinas, 2 interior); 'entreferro' = pontos dos
    triângulos de ar com centróide entre o raio externo do estator e o interno do rotor."""
    ex = D['E'][arch]
    if region == 'entreferro':
        return D['vac_tri'][ex['t']] & D['in_omega'][ex['t']]
    return D['code'][ex['pset']] == region


# --------------------------------------------------------------------------------------------
# figura
# --------------------------------------------------------------------------------------------
def _box(win):
    x, y, L = win
    return (x - L / 2, x + L / 2, y - L / 2, y + L / 2)


def _band_boundary(D, box, d):
    """Contorno de {dist(x, Γ) ≤ d} perto da janela (Γ = arestas de interface)."""
    import shapely
    xy, iface = D['xy'], D['iface']
    x0, x1, y0, y1 = box
    S = xy[iface]
    m = 2 * d
    near = ((S[..., 0].min(1) <= x1 + m) & (S[..., 0].max(1) >= x0 - m)
            & (S[..., 1].min(1) <= y1 + m) & (S[..., 1].max(1) >= y0 - m))
    zone = shapely.union_all(shapely.buffer(shapely.linestrings(S[near]), d))
    return shapely.boundary(zone)


def _draw_domain(ax, D, win=None, color='#c0392b'):
    """Setor completo (materiais em tons claros, interfaces finas) com o retângulo da
    janela win = (cx, cy, lado) -- coluna de localização da figura."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle
    from matplotlib.tri import Triangulation
    from src.data_gen.motor_constants import MATERIAL_ID
    xy, tri = D['xy'], D['tri']
    col = {MATERIAL_ID['iron_1008']: '#c9ced6', MATERIAL_ID['vacuum']: '#ffffff',
           MATERIAL_ID['N35p']: '#f3c9a8', MATERIAL_ID['copper']: '#e8d9a0'}
    ids = sorted(col)
    code = np.searchsorted(ids, D['elem_mat'])
    ax.tripcolor(Triangulation(xy[:, 0], xy[:, 1], tri), facecolors=code.astype(float),
                 cmap=ListedColormap([col[k] for k in ids]), vmin=-0.5, vmax=len(ids) - 0.5,
                 rasterized=True)
    ax.add_collection(LineCollection(xy[D['iface']], colors='k', linewidths=0.15))
    if win is not None:
        x0, x1, y0, y1 = _box(win)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=0.9))
    ax.autoscale()
    ax.set_aspect('equal', adjustable='datalim')    # painel no tamanho cheio (título alinhado)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
