"""
F2 arq_fno_gnn, arq_fno_bipartite, arq_fno_splitgnn: diagramas de blocos das 3 archs híbridas
do artigo, quadrados de config.COL_IN (fluxo de cima para baixo à esquerda, camada da GNN
aberta à direita). Sem dados.

Notação do artigo: tipos de nó V (vértice), E (elemento), C (cópia de vértice por material,
só no Split); r = relação; aresta i → j; g_ij = sig(MLP_{g,r}(e_ij)); m_ij = g_ij W_r h_i;
F_{j,r} = Σ_i m_ij; h_j^{(l+1)} = MLP_{u,τ(j)}([h_j ‖ F_{j,r1} ‖ ...]); x^τ, ũ^τ, Δ^τ, ŷ^τ:
entrada, FNO interpolado e reescalado, correção e saída nos nós do tipo τ.

Desenho: Node e Diagram (caixas, setas e rótulos) e uma função sq_* por bloco; textos em
strings.py, lado e fonte em config.py.
"""
import numpy as np

from src.postprocess.figures import config as C
from src.postprocess.figures.strings import T

W_UNITS = 100.0                                   # largura do desenho em unidades
COLORS = dict(data='white', fno='#DCEAF5', proj='#E2F0E6', gnn='#FCEBD5', gate='#F7DDEA')
EDGE = '0.25'
ARROW = '0.15'
FRAME = '0.45'
FX = 48                                           # x da moldura do detalhe (esquerda)


class Node:
    """Retângulo (ou círculo) centrado em (x, y) com âncoras nas bordas."""

    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h

    l = property(lambda s: (s.x - s.w / 2, s.y))
    r = property(lambda s: (s.x + s.w / 2, s.y))
    t = property(lambda s: (s.x, s.y + s.h / 2))
    b = property(lambda s: (s.x, s.y - s.h / 2))

    def at(self, side, d=0.0):
        """Ponto na borda `side` deslocado de d (ao longo da borda)."""
        x, y = getattr(self, side)
        return (x, y + d) if side in 'lr' else (x + d, y)


class Diagram:
    def __init__(self, H, width_in, fs):
        import matplotlib.pyplot as plt
        self.plt = plt
        self.H = H
        self.fs = fs
        self.fig = plt.figure(figsize=(width_in, width_in * H / W_UNITS))
        ax = self.fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W_UNITS)
        ax.set_ylim(0, H)
        ax.set_aspect('equal')
        ax.axis('off')
        self.ax = ax

    def box(self, x, y, w, h, txt, kind='data', fs=None, lw=0.8):
        from matplotlib.patches import FancyBboxPatch
        style = 'square,pad=0' if kind == 'data' else 'round,pad=0,rounding_size=1.0'
        self.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=style,
                                         fc=COLORS[kind], ec=EDGE, lw=lw, zorder=3))
        self.label(x, y, txt, fs or self.fs, linespacing=1.15)
        return Node(x, y, w, h)

    def op(self, x, y, sym, r=1.6):
        from matplotlib.patches import Circle
        self.ax.add_patch(Circle((x, y), r, fc='white', ec=EDGE, lw=0.8, zorder=3))
        self.label(x, y, sym, self.fs + 1)
        return Node(x, y, 2 * r, 2 * r)

    def bar_h(self, x0, x1, y, h=2.6, label=None, label_x=None):
        """Concatenação horizontal (entradas por cima, saída por baixo)."""
        from matplotlib.patches import Rectangle
        self.ax.add_patch(Rectangle((x0, y - h / 2), x1 - x0, h, fc='0.85', ec=EDGE, lw=0.8,
                                    zorder=3))
        if label:
            self.label((x0 + x1) / 2 if label_x is None else label_x, y, label, self.fs - 1.5)
        return Node((x0 + x1) / 2, y, x1 - x0, h)

    def label(self, x, y, txt, fs, linespacing=1.2, zorder=4):
        """Rótulo desenhado como contorno dos glifos (TextPath), com a tinta centrada em (x, y):
        o mesmo caminho no PNG e no PDF (o mathtext do ax.text sai em posições diferentes)."""
        from matplotlib.font_manager import FontProperties
        from matplotlib.patches import PathPatch
        from matplotlib.path import Path
        from matplotlib.textpath import TextPath
        from matplotlib.transforms import Affine2D, ScaledTranslation
        prop = FontProperties(size=fs)
        paths = []
        for k, line in enumerate(txt.split('\n')):
            tp = TextPath((0, 0), line, prop=prop)
            e = tp.get_extents()
            paths.append(tp.transformed(Affine2D().translate(-(e.x0 + e.x1) / 2,
                                                             -k * linespacing * fs)))
        path = Path.make_compound_path(*paths)
        e = path.get_extents()
        path = path.transformed(Affine2D().translate(-(e.x0 + e.x1) / 2, -(e.y0 + e.y1) / 2))
        trans = (Affine2D().scale(1 / 72) + self.fig.dpi_scale_trans
                 + ScaledTranslation(x, y, self.ax.transData))
        self.ax.add_patch(PathPatch(path, transform=trans, fc=self.plt.rcParams['text.color'],
                                    ec='none', lw=0, zorder=zorder))

    def stack(self, x, y, w, h, txt, kind, n=3, d=1.2):
        """Bloco repetido: n-1 cópias deslocadas atrás do bloco principal."""
        from matplotlib.patches import FancyBboxPatch
        for k in range(n - 1, 0, -1):
            self.ax.add_patch(FancyBboxPatch((x - w / 2 + k * d, y - h / 2 + k * d), w, h,
                                             boxstyle='round,pad=0,rounding_size=1.0',
                                             fc=COLORS[kind], ec=EDGE, lw=0.6, zorder=2.5))
        return self.box(x, y, w, h, txt, kind)

    def arrow(self, *pts, ls='-', color=ARROW, lw=0.8, head=True):
        from matplotlib.patches import FancyArrowPatch
        P = np.asarray(pts, float)
        if len(P) > 2:
            self.ax.plot(P[:-1, 0], P[:-1, 1], color=color, lw=lw, ls=ls, zorder=2.8,
                         solid_capstyle='butt')
        self.ax.add_patch(FancyArrowPatch(P[-2], P[-1], arrowstyle='-|>' if head else '-',
                                          mutation_scale=7, lw=lw, color=color, ls=ls,
                                          shrinkA=0, shrinkB=0, zorder=2.8))

    def text(self, x, y, s, fs=None, **kw):
        kw.setdefault('ha', 'center')
        kw.setdefault('va', 'center')
        self.ax.text(x, y, s, fontsize=fs or self.fs - 1, zorder=5, **kw)

    def frame(self, x0, y0, x1, y1, label, bottom=False, fs=None):
        from matplotlib.patches import FancyBboxPatch
        self.ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                         boxstyle='round,pad=0,rounding_size=1.5', fc='none',
                                         ec=FRAME, lw=0.8, ls=(0, (4, 2.5)), zorder=1))
        self.ax.text(x0 + 1.2, (y0 + 1.2) if bottom else (y1 - 1.2), label, ha='left',
                     va='bottom' if bottom else 'top', fontsize=fs or self.fs - 0.5,
                     style='italic', color='0.25', zorder=5)


# --------------------------------------------------------------------------------------------
# peças
# --------------------------------------------------------------------------------------------
GATE = r'$g_{ij}$'


def _fs():
    return C.FONT_DIAGRAM_PT


def _xg():
    return r'$x^{\mathrm{%s}}$' % T('grid')


def _yg():
    return r'$\hat y^{\mathrm{%s}}$' % T('grid')


def _h_next(t):
    return r'$h^{%s,(l+1)}_j$' % t


def _mlp(t):
    return r'MLP$_u^{%s}$' % t


def _arrow_lbl(a, b):
    return r'$%s \to %s$' % (a, b)


def _F(r):
    return r'$F_{j,%s}$' % r


def sq_left_single(D, t):
    """Coluna esquerda das híbridas de 1 tipo de nó t (V ou E), de cima para baixo."""
    cx = 21
    xin = D.box(cx, 92, 22, 7, _xg())
    fno = D.box(cx, 81.5, 30, 7, 'FNO', 'fno')
    pr = D.box(cx, 66, 38, 14, T('proj'), 'proj', fs=_fs() - 1)
    u = D.box(cx, 53, 10, 6, r'$\tilde u^{%s}$' % t)
    cat = D.op(cx, 44, r'$\|$', r=2.4)
    xn = D.box(38, 44, 10, 6, r'$x^{%s}$' % t)
    g = D.box(cx, 31, 24, 9, 'GNN', 'gnn')
    plus = D.op(cx, 17.5, r'$+$', r=2.4)
    yo = D.box(cx, 6, 12, 7, r'$\hat y^{%s}$' % t)
    D.arrow(xin.b, fno.t)
    D.arrow(fno.b, pr.t)
    D.text(cx + 1.5, 75.5, _yg(), ha='left')
    D.arrow(pr.b, u.t)
    D.arrow(u.b, cat.t)
    D.arrow(xn.l, cat.r)
    D.arrow(cat.b, g.t)
    D.arrow(g.b, plus.t)
    D.text(cx + 1.5, 23, r'$\Delta^{%s}$' % t, ha='left')
    D.arrow(plus.b, yo.t)
    D.arrow(u.l, (4, u.y), (4, plus.y), plus.l)                     # resíduo
    D.text(2.6, (u.y + plus.y) / 2, T('residual'), rotation=90)
    return g


def _msg_col(D, cx, e_txt, h_txt, W_txt, top=90, label=None, F_txt=None, cat_y=41, ew=8, hw=8,
             dx=5, gw=8.5, wW=8):
    """Mensagem em coluna: e_ij e h_i no topo; g_ij e W_r; ×; Σ (→ F_{j,r}). Devolve o Σ."""
    fs = _fs()
    e = D.box(cx - dx, top, ew, 6, e_txt, fs=fs - 0.5)
    h = D.box(cx + dx, top, hw, 6, h_txt, fs=fs - 0.5)
    gt = D.box(cx - dx, top - 13, gw, 7, GATE, 'gate')
    W = D.box(cx + dx, top - 13, wW, 7, W_txt, 'gnn')
    mul = D.op(cx + dx, top - 25, r'$\times$', r=2.2)
    sm = D.op(cx + dx, top - 35, r'$\Sigma$', r=2.2)
    D.arrow(e.b, gt.t)
    D.arrow(h.b, W.t)
    D.arrow(gt.b, (gt.x, mul.y), mul.l)
    D.arrow(W.b, mul.t)
    D.arrow(mul.b, sm.t)
    if label:
        D.text(cx, top + 5.6, label, fs=fs - 1)
    if F_txt:
        D.text(sm.x, (sm.y - 2.2 + cat_y + 1.3) / 2, F_txt, fs=fs - 1.5,
               bbox=dict(fc='white', ec='none', pad=0.5))
    return sm


def sq_gnn_detail(D):
    """FNO_GNN: grafo de vértices, 1 mensagem V→V (EdgeConvLayer)."""
    fs = _fs()
    D.frame(FX, 2, 98, 98, T('frame_gnn'), bottom=True, fs=fs - 1.5)
    s1 = _msg_col(D, 66, r'$e^{VV}_{ij}$', r'$h^V_i$', r'$W_{VV}$', label=_arrow_lbl('V', 'V'),
                  F_txt=_F('VV'), ew=10, hw=9, dx=6, wW=10)
    hv = D.box(90, 90, 9, 6, r'$h^V_j$', fs=fs - 0.5)
    cat = D.bar_h(62, 96, 41, label=None)
    upd = D.box(79, 28, 24, 8, _mlp('V'), 'gnn')
    out = D.box(79, 14, 16, 7, _h_next('V'))
    D.arrow(s1.b, (s1.x, cat.t[1]))
    D.arrow(hv.b, (hv.x, cat.t[1]))
    D.arrow(cat.b, (upd.x, upd.t[1]))
    D.arrow(upd.b, out.t)


def sq_bipartite_detail(D):
    """FNO_Bipartite: nós E atualizados; E→E sobre h^E e V→E sobre x^V."""
    fs = _fs()
    D.frame(FX, 2, 98, 98, T('frame_bip'), bottom=True, fs=fs - 1.5)
    s1 = _msg_col(D, 61, r'$e^{EE}_{ij}$', r'$h^E_i$', r'$W_{EE}$', label=_arrow_lbl('E', 'E'),
                  F_txt=_F('EE'), ew=9, hw=8, wW=9)
    s2 = _msg_col(D, 85, r'$e^{VE}_{ij}$', r'$x^V_i$', r'$W_{VE}$', label=_arrow_lbl('V', 'E'),
                  F_txt=_F('VE'), ew=9, hw=8, wW=9)
    hv = D.box(54, 55, 9, 6, r'$h^E_j$', fs=fs - 0.5)
    cat = D.bar_h(50, 96, 41, label=None)
    upd = D.box(73, 28, 24, 8, _mlp('E'), 'gnn')
    out = D.box(73, 14, 16, 7, _h_next('E'))
    for n in (s1, s2, hv):
        D.arrow(n.b, (n.x, cat.t[1]))
    D.arrow(cat.b, upd.t)
    D.arrow(upd.b, out.t)


def sq_split(D):
    fs = _fs()
    cE, cC = 11, 37                                                 # colunas dos ramos E e C
    xin = D.box(24, 93, 22, 7, _xg())
    fno = D.box(24, 83, 30, 7, 'FNO', 'fno')
    pr = D.box(24, 68, 38, 14, T('proj'), 'proj', fs=fs - 1)
    ue = D.box(cE, 55, 10, 6, r'$\tilde u^{E}$')
    uc = D.box(cC, 55, 10, 6, r'$\tilde u^{C}$')
    ce = D.op(cE, 45.5, r'$\|$', r=2.4)
    cc = D.op(cC, 45.5, r'$\|$', r=2.4)
    xe = D.box(19, 45.5, 6, 6, r'$x^{E}$')
    xc = D.box(29, 45.5, 6, 6, r'$x^{C}$')
    g = D.box(24, 32, 34, 9, 'GNN', 'gnn')
    pe = D.op(cE, 19, r'$+$', r=2.4)
    pc = D.op(cC, 19, r'$+$', r=2.4)
    oe = D.box(cE, 7, 11, 7, r'$\hat y^{E}$')
    oc = D.box(cC, 7, 11, 7, r'$\hat y^{C}$')
    D.arrow(xin.b, fno.t)
    D.arrow(fno.b, pr.t)
    D.text(25.5, 77.3, _yg(), ha='left')
    D.arrow(pr.at('b', cE - 24), ue.t)
    D.arrow(pr.at('b', cC - 24), uc.t)
    D.arrow(ue.b, ce.t)
    D.arrow(uc.b, cc.t)
    D.arrow(xe.l, ce.r)
    D.arrow(xc.r, cc.l)
    D.arrow(ce.b, (ce.x, g.t[1]))
    D.arrow(cc.b, (cc.x, g.t[1]))
    D.arrow((pe.x, g.b[1]), pe.t)
    D.arrow((pc.x, g.b[1]), pc.t)
    D.text(cE + 1.5, 24, r'$\Delta^{E}$', ha='left')
    D.text(cC + 1.5, 24, r'$\Delta^{C}$', ha='left')
    D.arrow(pe.b, oe.t)
    D.arrow(pc.b, oc.t)
    D.arrow(ue.l, (3, ue.y), (3, pe.y), pe.l)
    D.arrow(uc.r, (45, uc.y), (45, pc.y), pc.r)
    D.text(1.8, 38, T('residual'), rotation=90, fs=fs - 1.5)
    D.text(46.4, 38, T('residual'), rotation=90, fs=fs - 1.5)
    # detalhe: 3 mensagens + 2 atualizações (SplitGNNLayer); C→E e E→C leem o mesmo
    # cross_edge_attr (índice invertido): e^{CE}_{ij} e e^{CE}_{ji}
    D.frame(FX, 2, 98, 99, T('frame_split'), bottom=True, fs=fs - 1.5)
    kw = dict(top=89, ew=7, hw=7, dx=4, gw=7.5, wW=7.5)
    s1 = _msg_col(D, 57, r'$e^{EE}_{ij}$', r'$h^E_i$', r'$W_{EE}$', label=_arrow_lbl('E', 'E'),
                  F_txt=_F('EE'), **kw)
    s2 = _msg_col(D, 73, r'$e^{CE}_{ij}$', r'$h^C_i$', r'$W_{CE}$', label=_arrow_lbl('C', 'E'),
                  F_txt=_F('CE'), **kw)
    s3 = _msg_col(D, 89, r'$e^{CE}_{ji}$', r'$h^E_i$', r'$W_{EC}$', label=_arrow_lbl('E', 'C'),
                  F_txt=_F('EC'), **kw)
    he = D.box(53, 54, 8, 6, r'$h^E_j$', fs=fs - 0.5)
    hc = D.box(85, 54, 8, 6, r'$h^C_j$', fs=fs - 0.5)
    cat_e = D.bar_h(50, 81, 41, label=None)
    cat_c = D.bar_h(83, 97, 41, label=None)
    for n in (he, s1, s2):
        D.arrow(n.b, (n.x, cat_e.t[1]))
    for n in (hc, s3):
        D.arrow(n.b, (n.x, cat_c.t[1]))
    me = D.box(65.5, 28, 22, 8, _mlp('E'), 'gnn')
    mc = D.box(90, 28, 13, 8, _mlp('C'), 'gnn')
    oe_ = D.box(65.5, 14, 15, 7, _h_next('E'))
    oc_ = D.box(90, 14, 15, 7, _h_next('C'))
    D.arrow((me.x, cat_e.b[1]), me.t)
    D.arrow((mc.x, cat_c.b[1]), mc.t)
    D.arrow(me.b, oe_.t)
    D.arrow(mc.b, oc_.t)


def sq_fno_gnn(D):
    sq_left_single(D, 'V')
    sq_gnn_detail(D)


def sq_fno_bipartite(D):
    g = sq_left_single(D, 'E')
    xv = D.box(39, g.y, 10, 6, r'$x^{V}$')                         # nós V auxiliares (sem estado)
    D.arrow(xv.l, g.r)
    sq_bipartite_detail(D)


SQ = dict(fno_gnn=sq_fno_gnn, fno_bipartite=sq_fno_bipartite, fno_splitgnn=sq_split)


def _maker(key):
    def make():
        D = Diagram(100, width_in=C.COL_IN, fs=_fs())
        SQ[key](D)
        return D.fig, dict(params=dict(side_in=C.COL_IN, font_pt=_fs(), arch=key))
    return make


FIGURES = {f'F2_{k}': dict(name=f'arq_{k}', make=_maker(k), font=C.FONT_PT, tight=False)
           for k in SQ}
