"""
Gera as tabelas do artigo a partir dos dados já salvos (nada de inferência, FEMM ou recálculo de
métrica: só leitura dos JSONs das etapas de dados e dos logs das runs, e formatação).

    python -m scripts.make_tables --tab t0 torque      # algumas tabelas
    python -m scripts.make_tables --all [--out DIR]
    python -m scripts.make_tables --all --lang en      # versão em inglês: <nome>_en.tex

Padrão: saída em resultados/BLDC_138x276/dados/<nome>.tex, com <nome>.json de proveniência ao
lado (commit, alterações não commitadas, data, entradas com sha256, valores, comando).
--lang en: cabeçalhos em inglês (TAB_TEXT), ponto decimal, mesmos números, sem \\caption (as
legendas em inglês ficam no Overleaf); grava <nome>_en.tex e <nome>_en.json.

  main         tab_main.tex          tab:main      L1/L2 de superfície em Ω por arch e perda + pisos
                                                   (dados/regions.json; melhor época do dados/train_table.json)
  regions      tab_regions.tex       tab:regions   η e L1 por região (dados/regions.json +
                                                   dados/regions_gap_fe.json, de scripts/regions_gap_fe.py)
  airgap       tab_airgap.tex        tab:airgap    ε de B_r, B_θ no arco do entreferro (dados/gap_wave.json,
                                                   de scripts/gap_wave.py)
  torque       tab_torque.tex        tab:torque    erro absoluto do Arkkio, média e P95
                                                   (dados/torque/scatter_all/scatter_{mse,mae}.json -> stats)
  torque_fluxo tab_torque_fluxo.tex  tab:torque-fluxo  erro do torque de excitação pelo fluxo pelo arco
                                                   (dados/torque/scatter_all/flux_arc_table.json, de
                                                   scripts/torque_flux_arc.py)
  t0           tab_t0.tex            tab:t0        média e dp (n − 1) de ΔT0 (dados/torque/
                                                   theta_e_batch_{mse,mae}_summary.json)
  cost         tab_cost.tex          tab:cost      custo de inferência (dados/timing.json, de postprocess timing)
  hparams      tab_hparams.tex       tab:hparams   hiperparâmetros e tamanho dos modelos
                                                   (dados/train_table.json, de postprocess train-table)
"""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                  # também como `python scripts/make_tables.py`
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
DADOS = ROOT / 'resultados' / 'BLDC_138x276' / 'dados'
TORQUE = DADOS / 'torque'
SCATTER = TORQUE / 'scatter_all'
LOSSES = (('mse', 'MSE'), ('mae', 'MAE'))
ARCHS = ('FNO2d', 'FNO_GNN', 'FNO_BipartiteGNN', 'FNO_SplitGNN')

# --------------------------------------------------------------------------------------------
# Idioma (--lang): textos das tabelas por idioma; a coluna Representação da tab:main vem de
# figures/strings.py. Legendas (\caption) só em pt: as em inglês são escritas no Overleaf.
# --------------------------------------------------------------------------------------------
LANGS = ('pt', 'en')
_LANG = ['pt']
TAB_TEXT = {
    'pt': dict(
        arch='Arquitetura', loss='Perda', repr='Representação', train_loss='Perda de Treino',
        best_epoch='Melhor Época', model='Modelo', floor='Piso', mean='Média', std='Desvio padrão',
        regions=('Quinas', 'Fronteira s/ quinas', 'Interior', 'Entreferro', 'Ferro'),
        hparams=('Taxa de aprendizado', r'Fator de redução $\gamma$', r'Lift/proj (larg.$\times$cam.)',
                 r'FNO (larg.$\times$cam.)', r'GNN (larg.$\times$cam.)', 'Modos', 'Parâmetros (M)',
                 'Tempo de treino por época (s)', 'Pico de memória (GiB)'),
        hparams_note=r'Inclui a releitura de parte dos dados do disco a cada época, o conjunto de '
                     r'treino (20,3~MB por amostra) excede o cache de disco da máquina.',
        cost_femm='Tempo de Solução (FEMM)', cost_inf=r'\makecell{Inferência\\(ms)}',
        cost_speedup=r'\makecell{Aceleração\\($t_{\mathrm{FEMM}}/t_{\mathrm{inf}}$)}',
        cost_pre=r'\makecell{Pré-processamento\\da Entrada (ms)}'),
    'en': dict(
        arch='Architecture', loss='Loss', repr='Representation', train_loss='Training Loss',
        best_epoch='Best Epoch', model='Model', floor='Floor', mean='Mean', std='Standard deviation',
        regions=('Corners', 'Boundary excluding corners', 'Interior', 'Air gap', 'Iron'),
        hparams=('Learning rate', r'Decay factor $\gamma$', r'Lift/proj (width$\times$layers)',
                 r'FNO (width$\times$layers)', r'GNN (width$\times$layers)', 'Modes', 'Parameters (M)',
                 'Training time per epoch (s)', 'Peak memory (GiB)'),
        hparams_note=r'Includes re-reading part of the data from disk at every epoch, as the training '
                     r"set (20.3~MB per sample) exceeds the machine's disk cache.",
        cost_femm='Solution Time (FEMM)', cost_inf=r'\makecell{Inference\\(ms)}',
        cost_speedup=r'\makecell{Speedup\\($t_{\mathrm{FEMM}}/t_{\mathrm{inf}}$)}',
        cost_pre=r'\makecell{Input\\Preprocessing (ms)}'),
}
assert TAB_TEXT['pt'].keys() == TAB_TEXT['en'].keys()


def set_lang(lang):
    """Idioma das tabelas e dos textos de figures/strings.py (coluna Representação)."""
    from src.postprocess.figures import strings
    if lang not in LANGS:
        raise ValueError(f'idioma {lang!r} (esperado {LANGS})')
    _LANG[0] = lang
    strings.set_lang(lang)


def _t(key):
    """Texto `key` das tabelas no idioma atual."""
    return TAB_TEXT[_LANG[0]][key]


def _dec(s):
    """Separador decimal do idioma (o número vem formatado com ponto)."""
    return s.replace('.', ',') if _LANG[0] == 'pt' else s


def _caption(text):
    """Linha \\caption{...} (com quebra) em pt; vazia em en (legenda no Overleaf)."""
    return f'\\caption{{{text}}}\n' if _LANG[0] == 'pt' else ''


def _tex_label(arch):
    """Rótulo da arch no artigo (config.ARCH_LABEL) escapado para LaTeX."""
    from src.postprocess.figures.config import ARCH_LABEL
    return ARCH_LABEL[arch].replace('_', r'\_')


def _br(x, nd):
    """nd casas, separador decimal do idioma."""
    return _dec(f'{x:.{nd}f}')


def _jload(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


# --------------------------------------------------------------------------------------------
# tab:main
# --------------------------------------------------------------------------------------------
MAIN_FLOOR = {'FNO2d': 'grade', 'FNO_GNN': 'P1_nos', 'FNO_BipartiteGNN': 'P0_elem',
              'FNO_SplitGNN': 'P1_mat'}                  # piso da representação nativa (regions.json)
MAIN_REPR = {'FNO2d': 'repr_grid', 'FNO_GNN': 'repr_graph', 'FNO_BipartiteGNN': 'repr_graph_elem',
             'FNO_SplitGNN': 'repr_graph_split'}       # textos em figures/strings.py
MAIN_CAPTION = r"""Erro de $|B|$ no conjunto de teste. $L_{1}$ e $L_{2}$: erro de superfície em $\Omega$ (motor, sem os anéis de ar interno e externo), com cada modelo reconstruído em sua representação nativa, em \%% de $B_{\text{ref}} = %(bref)s$\,T, calculado em $\Omega$."""
MAIN_HEAD = r"""\begin{table*}[!t]
\renewcommand{\arraystretch}{1.2}
%(caption)s\label{tab:main}
\centering
\footnotesize
\begin{tabular}{lllccccc}
\toprule
& & & & \multicolumn{2}{c}{%(model)s} & \multicolumn{2}{c}{%(floor)s}\\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}
%(arch)s & %(repr)s & %(train_loss)s & %(best_epoch)s & $L_{1}$ (\%%) & $L_{2}$ (\%%) & $L_{1}$ (\%%) & $L_{2}$ (\%%)\\
\midrule
"""
TAB_TAIL = '\\bottomrule\n\\end{tabular}\n'


def tab_main():
    from src.postprocess.figures.strings import T
    src = DADOS / 'regions.json'
    res = _jload(src)
    R, F = res['runs'], res['floor_surface']
    bref = {k: R[f'{a}_{l}']['B_ref_global'] for a in ARCHS for l, _ in LOSSES for k in [f'{a}_{l}']}
    b0 = bref['FNO2d_mae']
    assert all(abs(v - b0) < 1e-6 for v in bref.values()), bref
    p_tt = DADOS / 'train_table.json'
    tt = _jload(p_tt)['runs']
    lines, vals, inputs = [], {}, [src, p_tt]
    for a in ARCHS:
        fl = F[MAIN_FLOOR[a]]['total']
        for l, L in LOSSES:
            r = R[f'{a}_{l}']
            ep = int(tt[f'{a}_{l}']['best_epoch'])
            assert ep == int(r['best_epoch']), (a, l, ep, r['best_epoch'])
            c = [r['total']['L1_area_pct'], r['total']['L2_area_pct'], fl['L1_area_pct'], fl['L2_area_pct']]
            lines.append(f"{_tex_label(a)} & {T(MAIN_REPR[a])} & {L} & {ep} & "
                         + ' & '.join(_br(v, 2) for v in c) + r' \\')
            vals[f'{a}_{l}'] = dict(best_epoch=ep, L1_pct=c[0], L2_pct=c[1], floor=MAIN_FLOOR[a],
                                    floor_L1_pct=c[2], floor_L2_pct=c[3])
    cap = _caption(MAIN_CAPTION % dict(bref=_br(b0, 3).replace(',', '{,}')))
    head = MAIN_HEAD % dict(caption=cap, **{k: _t(k) for k in ('model', 'floor', 'arch', 'repr',
                                                                'train_loss', 'best_epoch')})
    tex = head + '\n'.join(lines) + '\n' + TAB_TAIL + '\\end{table*}\n'
    return tex, dict(B_ref_T=b0, rows=vals), inputs


REGIONS_CAPTION = (r'Estratificação do erro de superfície por região no conjunto de teste (608 amostras), '
                   r'para $d = 0{,}216$\,mm. As três primeiras regiões são disjuntas e cobrem $\Omega$. '
                   r'O entreferro, $\Omega_{\mathrm{gap}}$, e o ferro, $\Omega_{\mathrm{fe}}$, são recortes '
                   r'sobrepostos a elas e não somam com as demais. $\eta$: fração do erro $L_{1}$ total de '
                   r'$\Omega$ contida na região, em \%. $L_{1}$: erro de superfície restrito à região e '
                   r'normalizado pela sua área, em \% de $B_{\text{ref}} = 0{,}683$\,T. Entre parênteses, a '
                   r'fração da área de $\Omega$ ocupada pela região.')


# --------------------------------------------------------------------------------------------
# tab:torque
# --------------------------------------------------------------------------------------------
TORQUE_CAPTION = r"""Erro absoluto do torque de Arkkio no conjunto de teste, em relação ao torque de Arkkio sobre o campo de referência. Média e percentil 95 dos valores absolutos por amostra. Os valores relativos são normalizados pelo valor eficaz do torque de referência no conjunto de teste, $T_{\mathrm{ref}}^{\mathrm{rms}} = %(rms)s$\,mN$\cdot$m."""
TORQUE_HEAD = r"""\begin{table}[!t]
\renewcommand{\arraystretch}{1.2}
%(caption)s\label{tab:torque}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llcccc}
\toprule
 & & \multicolumn{2}{c}{%(mean)s} & \multicolumn{2}{c}{$P_{95}$} \\
\cmidrule(lr){3-4} \cmidrule(lr){5-6}
%(arch)s & %(loss)s & mN$\cdot$m & \%% & mN$\cdot$m & \%% \\
\midrule
"""


def tab_torque():
    """stats de scatter_{loss}.json (postprocess torque scatter): mae_mNm, p95_abs_err_mNm e o
    rms da referência; % = 100·valor/rms."""
    paths = {l: SCATTER / f'scatter_{l}.json' for l, _ in LOSSES}
    st = {l: _jload(p)['stats'] for l, p in paths.items()}
    rms_all = {(l, a): st[l][f'pred_{a}']['rms_ref_mNm'] for l, _ in LOSSES for a in ARCHS}
    rms = rms_all['mse', 'FNO2d']
    assert all(abs(v - rms) < 1e-9 for v in rms_all.values()), rms_all
    lines, vals = [], {}
    for a in ARCHS:
        for l, L in LOSSES:
            s = st[l][f'pred_{a}']
            m, p = s['mae_mNm'], s['p95_abs_err_mNm']
            v = (m, 100 * m / rms, p, 100 * p / rms)
            vals[f'{a}_{l}'] = dict(mean_mNm=v[0], mean_pct=v[1], p95_mNm=v[2], p95_pct=v[3], n=s['n'])
            lines.append(f"{_tex_label(a):<15}& {L} & " + ' & '.join(_br(x, 1) for x in v) + r' \\')
    cap = _caption(TORQUE_CAPTION % dict(rms=_br(rms, 1).replace(',', '{,}')))
    tex = TORQUE_HEAD % dict(caption=cap, mean=_t('mean'), arch=_t('arch'), loss=_t('loss')) \
        + '\n'.join(lines) + '\n' + TAB_TAIL + '\\end{table}\n'
    return tex, dict(rms_ref_mNm=rms, rows=vals), list(paths.values())


# --------------------------------------------------------------------------------------------
# tab:hparams
# --------------------------------------------------------------------------------------------
HPARAMS_CAPTION = r"""Hiperparâmetros e tamanho dos modelos. Tempo de treino por época (média das runs MSE e MAE) e pico de memória (maior valor entre as duas runs) medidos no treinamento em uma NVIDIA L40S."""
HPARAMS_HEAD = r"""\begin{table*}[!t]
\renewcommand{\arraystretch}{1.2}
%(caption)s\label{tab:hparams}
\centering
\footnotesize
\begin{threeparttable}
\begin{tabular}{lcccc}
\toprule
& %(archs)s \\
\midrule
"""
HPARAMS_FOOT = r"""\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]
\footnotesize
\item[*]%(note)s
\end{tablenotes}
\end{threeparttable}
\end{table*}
"""
HPARAMS_TNOTE = {'FNO_SplitGNN': r'\tnote{*}'}          # nota no tempo por época


def _cfg_get(ac, key):
    """Chave do arch_cfg: FNO2d usa os nomes sem o prefixo 'fno_'."""
    return ac[key] if key in ac else ac[key.removeprefix('fno_')]


def tab_hparams():
    """Linhas e fontes:
      Taxa de aprendizado      train_table.json (config.json): lr
      Fator de redução γ       train_table.json (config.json): scheduler_gamma (StepLR)
      Lift/proj (larg.×cam.)   train_table.json (config.json): arch_cfg (fno_)lift_width × (fno_)lift_layers (= proj)
      FNO (larg.×cam.)         train_table.json (config.json): arch_cfg (fno_)conv_width × (fno_)conv_layers
      GNN (larg.×cam.)         train_table.json (config.json): arch_cfg gnn_node_width × gnn_n_layers ('---' no FNO2d)
      Modos                    train_table.json (config.json): arch_cfg (fno_)modes1 × (fno_)modes2
      Parâmetros (M)           train_table.json: n_params_real / 1e6 (run_summary.json)
      Tempo por época (s)      train_table.json: median_train_time_s (mediana da coluna
                               train_time_s do epochs.csv: só o treino), média das runs MSE e MAE
      Pico de memória (GiB)    train_table.json: gpu_peak_mem_gib (run_summary.json), maior das runs
                               MSE e MAE
    Todos os valores que não variam entre MSE e MAE são conferidos iguais nas duas runs."""
    p_tt = DADOS / 'train_table.json'
    tt = _jload(p_tt)['runs']
    inputs, cols, vals = [p_tt], {}, {}
    for a in ARCHS:
        rr = [tt[f'{a}_{l}'] for l, _ in LOSSES]
        cf = rr
        same = lambda f: (lambda v: v if all(x == v[0] for x in v) else (_ for _ in ()).throw(
            AssertionError(f'{a}: valores diferentes entre MSE e MAE: {v}')))([f(c) for c in cf])[0]
        ac = same(lambda c: c['arch_cfg'])
        lift = (_cfg_get(ac, 'fno_lift_width'), _cfg_get(ac, 'fno_lift_layers'))
        assert lift == (_cfg_get(ac, 'fno_proj_width'), _cfg_get(ac, 'fno_proj_layers')), (a, ac)
        gnn = (ac['gnn_node_width'], ac['gnn_n_layers']) if 'gnn_node_width' in ac else None
        npar = same(lambda c: c['n_params_real'])
        assert all(r['n_params_real'] == npar for r in rr), a
        ep = [r['median_train_time_s'] for r in rr]
        mem = [r['gpu_peak_mem_gib'] for r in rr]
        v = dict(lr=same(lambda c: c['lr']), gamma=same(lambda c: c['scheduler_gamma']),
                 scheduler=same(lambda c: c['scheduler']), lift=lift,
                 fno=(_cfg_get(ac, 'fno_conv_width'), _cfg_get(ac, 'fno_conv_layers')), gnn=gnn,
                 modes=(_cfg_get(ac, 'fno_modes1'), _cfg_get(ac, 'fno_modes2')), n_params=npar,
                 train_time_s_median_runs=ep, epoch_time_s=float(np.mean(ep)), gpu_peak_gib_runs=mem,
                 gpu_peak_gib=max(mem), runs=[r['run_dir'] for r in rr])
        assert v['scheduler'] == 'step', (a, v['scheduler'])
        vals[a] = v
        x = lambda t: f'{t[0]}$\\times${t[1]}'
        cols[a] = [_br_g(v['lr']), _br_g(v['gamma']), x(lift), x(v['fno']), x(gnn) if gnn else '---',
                   x(v['modes']), _br(npar / 1e6, 2), _br(v['epoch_time_s'], 1) + HPARAMS_TNOTE.get(a, ''),
                   _br(v['gpu_peak_gib'], 1)]
    names = _t('hparams')
    lines = [f'{n} & ' + ' & '.join(cols[a][i] for a in ARCHS) + r' \\' for i, n in enumerate(names)]
    tex = HPARAMS_HEAD % dict(caption=_caption(HPARAMS_CAPTION), archs=' & '.join(_tex_label(a) for a in ARCHS)) \
        + '\n'.join(lines) + '\n' + HPARAMS_FOOT % dict(note=_t('hparams_note'))
    return tex, vals, inputs


def _br_g(x):
    """Formato curto (:g), separador decimal do idioma."""
    return _dec(f'{x:g}')


# --------------------------------------------------------------------------------------------
# Linhas no layout do artigo: nome da arch (config.ARCH_LABEL) nas duas linhas (MSE e MAE), sem
# \addlinespace, colunas alinhadas com espaços.
# --------------------------------------------------------------------------------------------
def _neg(s):
    """Sinal de menos em modo matemático."""
    return s.replace('-', '$-$')


def _aligned(rows):
    """rows: listas de células (str) -> linhas 'a & b & ... \\\\' com cada coluna (menos a
    última) completada com espaços até a maior largura da coluna."""
    w = [max(len(r[j]) for r in rows) for j in range(len(rows[0]))]
    return [' & '.join(c.ljust(w[j]) if j < len(r) - 1 else c for j, c in enumerate(r)) + r' \\'
            for r in rows]


def _arch_loss_rows():
    """(arch, loss, 'MSE'|'MAE', rótulo LaTeX) na ordem do artigo."""
    return [(a, l, L, _tex_label(a)) for a in ARCHS for l, L in LOSSES]


# --------------------------------------------------------------------------------------------
# tab:regions
# --------------------------------------------------------------------------------------------
def tab_regions():
    """Quinas, fronteira sem quinas e interior (regions.json, d padrão): η (%, 1 casa) e L1 (%,
    2 casas); entreferro e ferro (regions_gap_fe.json): só L1. Fração de área de Ω no
    cabeçalho: pontos da malha (as runs de superfície 'mesh', FNO_GNN_mse)."""
    p_reg, p_new = DADOS / 'regions.json', DADOS / 'regions_gap_fe.json'
    reg, new = _jload(p_reg), _jload(p_new)
    dk = f"{reg['params']['d_default_mm']:g}"
    orig = ('quinas', 'fronteira_sem_quinas', 'interior')
    ref = 'FNO_GNN_mse'                                   # conjunto de pontos 'mesh'
    af = [100 * reg['runs'][ref]['by_d'][dk][g]['area_frac'] for g in orig]
    af += [new['runs'][ref][g]['area_frac_pct'] for g in ('gap', 'fe')]
    names = ('Quinas', 'Fronteira s/ quinas', 'Interior', 'Entreferro', 'Ferro')   # chaves do .json
    shown = _t('regions')
    head = ' & '.join([f'\\multicolumn{{2}}{{c}}{{{n} ({_br(a, 1)}\\,\\%)}}' for n, a in zip(shown[:3], af[:3])]
                      + [f'{n} ({_br(a, 1)}\\,\\%)' for n, a in zip(shown[3:], af[3:])])
    cap = _caption(REGIONS_CAPTION).rstrip('\n')
    L = [r'\begin{table*}[!t]', r'\renewcommand{\arraystretch}{1.2}'] + ([cap] if cap else []) + [
         r'\label{tab:regions}', r'\centering', r'\footnotesize',
         r'\begin{tabular}{ll cccccc@{\hspace{3\tabcolsep}}cc}', r'\toprule',
         f' & & {head} \\\\',
         r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-9}\cmidrule(lr){10-10}',
         f"{_t('arch')} & {_t('loss')} & " + ' & '.join([r'$\eta$ & $L_{1}$'] * 3 + [r'$L_{1}$'] * 2) + r' \\',
         r'\midrule']
    vals, rows = dict(area_frac_pct=dict(zip(names, af)), rows={}), []
    for a, l, Lo, tex in _arch_loss_rows():
        k = f'{a}_{l}'
        b = reg['runs'][k]['by_d'][dk]
        v = [(100 * b[g]['L1_contrib_frac'], b[g]['L1_area_pct']) for g in orig]
        v += [(new['runs'][k][g]['eta_pct'], new['runs'][k][g]['L1_pct']) for g in ('gap', 'fe')]
        vals['rows'][k] = {n: dict(eta_pct=e, L1_pct=l1) for n, (e, l1) in zip(names, v)}
        rows.append([tex, Lo] + [c for e, l1 in v[:3] for c in (_br(e, 1), _br(l1, 2))]
                    + [_br(l1, 2) for _, l1 in v[3:]])
    L += _aligned(rows) + [r'\bottomrule', r'\end{tabular}', r'\end{table*}']
    return '\n'.join(L) + '\n', vals, [p_reg, p_new]


# --------------------------------------------------------------------------------------------
# tab:airgap
# --------------------------------------------------------------------------------------------
def tab_airgap():
    """ε_r, ε_θ (média) e P95 no arco do entreferro, % do B_ref (gap_wave.json)."""
    p = DADOS / 'gap_wave.json'
    res = _jload(p)
    keys = ('eps_r_mean_pct', 'eps_t_mean_pct', 'eps_r_p95_pct', 'eps_t_p95_pct')
    L = [r'\begin{tabular}{ll cccc}', r'\toprule',
         f"{_t('arch')} & {_t('loss')} & " + r'$\varepsilon_{r}$ (\%) & $\varepsilon_{\theta}$ (\%) & '
         r'$P95_{r}$ (\%) & $P95_{\theta}$ (\%) \\', r'\midrule']
    vals, rows = {}, []
    for a, l, Lo, tex in _arch_loss_rows():
        g = res['runs'][f'{a}_{l}']
        vals[f'{a}_{l}'] = {k: g[k] for k in keys}
        rows.append([tex, Lo] + [_br(g[k], 2) for k in keys])
    L += _aligned(rows) + [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L) + '\n', vals, [p]


# --------------------------------------------------------------------------------------------
# tab:torque-fluxo
# --------------------------------------------------------------------------------------------
def tab_torque_fluxo():
    """Média e P95 de |T_fluxo − T_Arkkio,ref| (mN·m e % de T_ref^rms), flux_arc_table.json."""
    p = SCATTER / 'flux_arc_table.json'
    t = _jload(p)['table']
    keys = ('mean_mNm', 'mean_pct', 'p95_mNm', 'p95_pct')
    vals, rows = {}, []
    for a, l, Lo, tex in _arch_loss_rows():
        s = t[f'{a}_{l}']
        vals[f'{a}_{l}'] = {k: s[k] for k in keys}
        rows.append([tex, Lo] + [_neg(_br(s[k], 1)) for k in keys])
    return '\n'.join(_aligned(rows)) + '\n', vals, [p]


# --------------------------------------------------------------------------------------------
# tab:t0
# --------------------------------------------------------------------------------------------
def _num_t0(v):
    """1 casa, separador decimal do idioma, sinal de menos em modo matemático."""
    return (r'$-$' if round(v, 1) < 0 else '') + _dec(f'{abs(v):.1f}')


def tab_t0():
    """Média e desvio padrão amostral (n − 1) de ΔT0 = T0_pred − T0_ref por arch e perda, nas
    80 amostras do batch θe (T0 do ajuste T ≈ T0 + A·cos(θe − φ) do summarize_batch), em mN·m
    e em % de T_ref^rms (valor eficaz do torque de referência no teste, o da tab:torque:
    stats de scatter_mse.json)."""
    paths = {l: TORQUE / f'theta_e_batch_{l}_summary.json' for l, _ in LOSSES}
    p_sc = SCATTER / 'scatter_mse.json'
    rms = _jload(p_sc)['stats']['pred_FNO2d']['rms_ref_mNm']
    S = {}
    for l, _ in LOSSES:
        summ = _jload(paths[l])
        for a in ARCHS:
            dt0 = np.array([p['dT0'] for p in summ['per_sample']['pred_' + a]])
            S[l, a] = (float(dt0.mean()), float(dt0.std(ddof=1)), int(len(dt0)))
    assert round(S['mae', 'FNO_SplitGNN'][0], 1) == -72.9      # valor do texto do artigo
    eol = ' ' + '\\' * 2
    m_, s_ = _t('mean'), _t('std')
    lines = [r'\begin{tabular}{llcccc}', r'\toprule',
             f"{_t('arch')} & {_t('loss')} & {m_} " + r'(mN$\cdot$m) & ' + f'{m_} ' + r'(\%) & '
             + f'{s_} ' + r'(mN$\cdot$m) & ' + f'{s_} ' + r'(\%)' + eol, r'\midrule']
    rows = []
    for a, l, Lo, tex in _arch_loss_rows():
        m, sd, _ = S[l, a]
        rows.append([tex, Lo, _num_t0(m), _num_t0(100 * m / rms), _num_t0(sd), _num_t0(100 * sd / rms)])
    lines += _aligned(rows) + [r'\bottomrule', r'\end{tabular}']
    vals = dict(T_ref_rms_mNm=rms,
                rows={f'{a}_{l}': dict(dT0_mean_mNm=m, dT0_mean_pct=100 * m / rms, dT0_std_ddof1_mNm=sd,
                                       dT0_std_pct=100 * sd / rms, n=n) for (l, a), (m, sd, n) in S.items()})
    return '\n'.join(lines) + '\n', vals, list(paths.values()) + [p_sc]


# --------------------------------------------------------------------------------------------
# tab:cost
# --------------------------------------------------------------------------------------------
COST_CAPTION = r"""Custo de inferência mediano por amostra, considerando a malha pré-processada (inferência de lote unitário)."""
COST_TEX = r"""\begin{table}[!t]
\renewcommand{\arraystretch}{1.2}
%(caption)s\label{tab:cost}
\centering
\footnotesize
\begin{tabular}{lccc}
\toprule
\multicolumn{4}{l}{%(cost_femm)s: %(femm)s ms} \\
\midrule
%(arch)s & %(cost_inf)s & %(cost_speedup)s & %(cost_pre)s\\
\midrule
%(rows)s
\bottomrule
\end{tabular}
\end{table}
"""


def tab_cost():
    """t_FEMM, t_inf (lote 1), aceleração t_FEMM/t_inf (inteiro, sem arredondar t_inf antes) e
    t_pre, medianas entre amostras do timing.json; ms com 1 casa."""
    p = DADOS / 'timing.json'
    d = _jload(p)
    fp, inf = d['femm_preproc'], d['inference']
    if fp['sample_idx'] != inf['sample_idx']:
        raise RuntimeError('femm_preproc e inference com amostras diferentes')
    t_femm = fp['femm_ms'][fp['t_femm_key']]
    by_arch = {r['arch']: r for r in inf['runs'].values()}
    vals, rows = {}, []
    for a in ARCHS:
        r = by_arch[a]
        ti, tp = r['batch1']['ms'], fp['pre_total_ms'][a]
        sp = t_femm['median'] / ti['median']
        vals[a] = dict(loss=r['loss'], run=r['run'], t_inf_ms=ti, t_pre_ms=tp,
                       frac_femm_pct=100 * ti['median'] / t_femm['median'], speedup_infer_only_batch1=sp,
                       speedup_pre_plus_infer_batch1=t_femm['median'] / (tp['median'] + ti['median']),
                       pre_frac_femm_pct=100 * tp['median'] / t_femm['median'], batch_max=r['batch_max'],
                       infer_batchmax_ms_per_sample=r['batch_max_ms_per_sample'])
        rows.append([_tex_label(a), _br(ti['median'], 1), f'{sp:.0f}', _br(tp['median'], 1)])
    tex = COST_TEX % dict(caption=_caption(COST_CAPTION), femm=_br(t_femm['median'], 1),
                          rows='\n'.join(_aligned(rows)),
                          **{k: _t(k) for k in ('arch', 'cost_femm', 'cost_inf', 'cost_speedup', 'cost_pre')})
    e2e = [v['speedup_pre_plus_infer_batch1'] for v in vals.values()]
    pre = [v['pre_frac_femm_pct'] for v in vals.values()]
    return tex, dict(note='medianas entre amostras (ms/amostra); aceleração = t_FEMM/t_inf (só inferência); '
                          'IQR entre amostras em t_*_ms', t_femm_ms=t_femm, rows=vals,
                     faixa_aceleracao_ponta_a_ponta=[min(e2e), max(e2e)],
                     faixa_pre_frac_femm_pct=[min(pre), max(pre)]), [p]


# --------------------------------------------------------------------------------------------
TABLES = {'main': ('tab_main', tab_main), 'regions': ('tab_regions', tab_regions),
          'airgap': ('tab_airgap', tab_airgap), 'torque': ('tab_torque', tab_torque),
          'torque_fluxo': ('tab_torque_fluxo', tab_torque_fluxo), 't0': ('tab_t0', tab_t0),
          'cost': ('tab_cost', tab_cost), 'hparams': ('tab_hparams', tab_hparams)}


def write(key, out_dir: Path):
    """<out_dir>/<nome>.tex + <nome>.json (proveniência) -> caminhos."""
    from src.postprocess.figures import provenance as P
    name, fn = TABLES[key]
    if _LANG[0] != 'pt':                                 # versão traduzida: <nome>_<idioma>
        name = f'{name}_{_LANG[0]}'
    tex, vals, inputs = fn()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    g = P.git_info()
    p_tex = out_dir / f'{name}.tex'
    p_tex.write_text(tex, encoding='utf-8')
    rec = dict(table=key, name=name, commit=g['commit'], dirty=g['dirty'], dirty_files=g['dirty_files'],
               date=datetime.now().astimezone().isoformat(timespec='seconds'),
               generator=f'scripts/make_tables.py:{fn.__name__}', doc=(fn.__doc__ or '').strip() or None,
               inputs=[P.file_record(p) for p in inputs], values=vals,
               outputs=[P.file_record(p_tex)],
               command=' '.join([Path(sys.argv[0]).name, *sys.argv[1:]]))
    if _LANG[0] != 'pt':                                 # o .json da versão pt fica como era
        rec['lang'] = _LANG[0]
    p_json = out_dir / f'{name}.json'
    p_json.write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    return p_tex, p_json


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--tab', nargs='+', choices=list(TABLES))
    g.add_argument('--all', action='store_true')
    ap.add_argument('--out', type=Path, default=DADOS)
    ap.add_argument('--lang', choices=LANGS, default='pt')
    a = ap.parse_args()
    set_lang(a.lang)
    for k in (list(TABLES) if a.all else a.tab):
        p_tex, p_json = write(k, a.out)
        print(f'{k}: {p_tex}, {p_json}')


if __name__ == '__main__':
    main()
