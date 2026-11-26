"""
Textos das figuras do artigo (rótulos de eixos, colorbars, títulos de painéis, blocos dos
diagramas) por idioma. Trocar o idioma: set_lang('en') ou make_figures --lang en.
Rótulos das archs ficam em config.ARCH_LABEL (iguais nos dois idiomas).
"""
LANGS = ('pt', 'en')
_LANG = ['pt']

STRINGS = {
    'pt': {
        # F3 / F4
        'cb_B_ref': r'Densidade de fluxo $|\mathbf{B}|$ (T)',
        'cb_err_abs': r'Erro absoluto de $|\mathbf{B}|$ (T)',
        'panel_ref': 'FEMM',
        # F5
        'cb_dB': r'$\Delta|\mathbf{B}|$ (T)',
        'col_domain': 'Domínio',
        'row_corner': 'Quina',
        'row_interface': 'Interface',
        'row_gap': 'Entreferro',
        # F2 (diagramas)
        'grid': 'grade',
        'proj': 'Interpolação e\nreescala\ngrade ' + r'$\to$' + ' grafo',
        'residual': 'resíduo',
        'frame_gnn': 'Camada da GNN',
        'frame_bip': 'Camada da GNN bipartida',
        'frame_split': 'Camada da GNN por material',
        # F6 (permeabilidade)
        'f6_B': r'$|\mathbf{B}|$ (T)',
        'f6_H': r'$H$ (A/m)',
        'f6_mu_star': r'$\mu_{{\max}} = {mu}$ em $B^* = {b}$ T',
        # F7 (forma de onda no entreferro)
        'f7_ref': 'Referência (FEMM)',
        'f7_arc': r'arco $r_m$',
        'f7_legend_title': r'$B_r$: eixo esq., tom escuro  |  $B_\theta$: eixo dir., tom claro',
        'f7_theta': r'$\theta$ mecânico (°)',
        'f7_Br': r'$B_r$ (T)',
        'f7_Bt': r'$B_\theta$ (T)',
        'mat_iron': 'Ferro',
        'mat_copper': 'Cobre',
        'mat_air': 'Ar',
        'mat_mag_pos': 'Ímã (M+)',
        'mat_mag_neg': 'Ímã (M−)',
        # F8 (paridade do T0)
        'f8_x': r'$T_0^{\mathrm{ref}}$ (mN·m)',
        'f8_y': r'$T_0^{\mathrm{pred}}$ (mN·m)',
        'f8_identity': 'y = x',
        # F9 (representações de entrada)
        'f9_title_grid': 'Grade polar',
        'f9_title_mesh': 'Malha como grafo',
        'f9_title_bip': 'Grafo bipartido',
        'f9_title_split': 'Grafo por material',
        'f9_cell': 'Célula da grade',
        'f9_vertex': 'Nó de vértice',
        'f9_elem': 'Nó de elemento',
        'f9_mesh_edge': 'Aresta da malha',
        'f9_ee_edge': 'Aresta elemento–elemento',
        'f9_ve_edge': 'Aresta vértice–elemento',
        # tab:main (coluna Representação)
        'repr_grid': 'Grade',
        'repr_graph': 'Grafo',
        'repr_graph_elem': 'Grafo (alvo: elementos)',
        'repr_graph_split': 'Grafo (alvo: nós duplicados)',
    },
    'en': {
        'cb_B_ref': r'Flux density $|\mathbf{B}|$ (T)',
        'cb_err_abs': r'Absolute error of $|\mathbf{B}|$ (T)',
        'panel_ref': 'FEMM',
        'cb_dB': r'$\Delta|\mathbf{B}|$ (T)',
        'col_domain': 'Domain',
        'row_corner': 'Corner',
        'row_interface': 'Interface',
        'row_gap': 'Air gap',
        'grid': 'grid',
        'proj': 'Interpolation and\nrescaling\ngrid ' + r'$\to$' + ' graph',
        'residual': 'residual',
        'frame_gnn': 'GNN layer',
        'frame_bip': 'Bipartite GNN layer',
        'frame_split': 'Material-split GNN layer',
        'f6_B': r'$|\mathbf{B}|$ (T)',
        'f6_H': r'$H$ (A/m)',
        'f6_mu_star': r'$\mu_{{\max}} = {mu}$ at $B^* = {b}$ T',
        'f7_ref': 'Reference (FEMM)',
        'f7_arc': r'arc $r_m$',
        'f7_legend_title': r'$B_r$: left axis, dark shade  |  $B_\theta$: right axis, light shade',
        'f7_theta': r'Mechanical angle $\theta$ (°)',
        'f7_Br': r'$B_r$ (T)',
        'f7_Bt': r'$B_\theta$ (T)',
        'mat_iron': 'Iron',
        'mat_copper': 'Copper',
        'mat_air': 'Air',
        'mat_mag_pos': 'Magnet (M+)',
        'mat_mag_neg': 'Magnet (M−)',
        'f8_x': r'$T_0^{\mathrm{ref}}$ (mN·m)',
        'f8_y': r'$T_0^{\mathrm{pred}}$ (mN·m)',
        'f8_identity': 'y = x',
        'f9_title_grid': 'Polar grid',
        'f9_title_mesh': 'Mesh as a graph',
        'f9_title_bip': 'Bipartite graph',
        'f9_title_split': 'Material-split graph',
        'f9_cell': 'Grid cell',
        'f9_vertex': 'Vertex node',
        'f9_elem': 'Element node',
        'f9_mesh_edge': 'Mesh edge',
        'f9_ee_edge': 'Element–element edge',
        'f9_ve_edge': 'Vertex–element edge',
        'repr_grid': 'Grid',
        'repr_graph': 'Graph',
        'repr_graph_elem': 'Graph (target: elements)',
        'repr_graph_split': 'Graph (target: duplicated nodes)',
    },
}
DECIMAL = {'pt': ',', 'en': '.'}
# Unidades sempre entre parênteses, no padrão do IEEE: 'Grandeza (T)'.


def set_lang(lang):
    if lang not in LANGS:
        raise ValueError(f'idioma {lang!r} (esperado {LANGS})')
    _LANG[0] = lang


def lang():
    return _LANG[0]


def T(key):
    """Texto `key` no idioma atual."""
    return STRINGS[_LANG[0]][key]


def num(v, fmt='g'):
    """Número com o separador decimal do idioma (e sinal de menos tipográfico)."""
    return format(v, fmt).replace('.', DECIMAL[_LANG[0]]).replace('-', '−')
