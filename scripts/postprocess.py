"""
postprocess.py
--------------
Executável do pós-processamento (código em src/postprocess/) — só gabarito SMOOTH.
Nada aqui treina nem desenha; lê as runs em data/logs/ e grava os números (json/npz) em
resultados/<dataset>/dados/. Figuras do artigo: scripts/make_figures; tabelas:
scripts/make_tables.

Subcomandos:
  eval [N_AMOSTRAS] [--subset test|val] — os 6 runs da bateria (3 archs × mse/mae, best.pth)
      nos chunks do subset (padrão 'test', nunca visto no treino; 'val' = conjunto da parada e
      do best.pth; N -> as N primeiras amostras). ERRO DE SUPERFÍCIE: superfície discreta
      do modelo × superfície do FEMM (B suavizado P1 descontínuo), L1_A / L2_A / B_ref:
        FNO2d  -> grade (constante na célula) por interseção célula ∩ triângulo;
        FNO_BipartiteGNN -> P0 (constante no elemento) na própria malha;
        demais -> P1 contínuo dos valores nodais na própria malha.
      Pisos (o gabarito em cada representação): floor_surface (grade, P1_nos, P0_elem).
      Saída: dados/eval_smooth.json + eval_smooth_per_sample.npz
      Secundário: erro de |B| ponto a ponto nos nós (MAE_pt, L2_pt, L1_A, L2_A com área
      dual) -> runs[k]['nodal'], floor_nodal, npz nodal_*.
      Malha: n_nodes / n_elems por amostra no .npz; mesh_stats no JSON.

  surface IDX [LOSS] — erro no domínio em 1 amostra (artigo, "Pisos de representação e erro
      no domínio"): archs do artigo (FNO2d, FNO_GNN, FNO_BipartiteGNN, FNO_SplitGNN N_base;
      loss LOSS, default mae), cada uma na superfície nativa (grade, P1_nos, P0_elem, P1_mat),
      com o layout, o Split e Ω do regions (_regions_sample); L1_A/L2_A/B_ref só em Ω.
      Mapa e_tri = Σe·w/Σw por triângulo (surface_error_per_triangle); fora de Ω em cinza.
      Escala comum: vmax = p99 dos 4 mapas em Ω, para cima em 0,01 T (--vmax fixa à mão).
      Saída: dados/surface_error/sample_XXXXXX_<loss>.{json,npz} (e_tri por arch, b_tri_ref,
      in_omega, malha; JSON com 'checks' contra o regions), lidos pelas figuras F3/F4
      (scripts/make_figures).
  surface --pct P [LOSS] [--eval-data DIR] [--ref-run FNO2d_mae] — a amostra do percentil P
      do L1_A de superfície da --ref-run no .npz do eval (sem Ω); sufixo _P<P>.

  train-table [--out DIR] — tabela de treinamento dos 6 runs da bateria bldc e das 2 do
      FNO_SplitGNN a partir dos logs (config.json,
      run_summary.json, epochs.csv; nada recalculado): parâmetros, pico de memória da GPU,
      tempo mediano por época (treino / avaliação / métricas) e total, melhor/última época,
      motivo da parada, hardware registrado. Saída: dados/train_table.json.

  regions [N] [--d MM ...] [--d-max MM] [--n-bins K] [--bin-scale lin|log]
      [--ang-canto GRAUS] — erro de superfície por faixas de distância, elementos cortados:
      cada ponto de quadratura (os mesmos do eval) pela SUA distância euclidiana exata a
      Γ (arestas entre materiais) e a 𝒱_c (vértices de canto: mudança de direção >
      ang_canto, ramificação ou ≥ 3 materiais), com a costura periódica de 120° (cópias
      giradas de ±120°). Ω = só o motor: sem os rótulos vacuum do furo interno (r <
      stator_inner/2) e do ar externo (r > rotor_outer/2); pontos fora de Ω não entram em
      região, total nem B_ref. Ω_f(d) = dist(x,Γ) ≤ d, Ω_q(d) = dist(x,𝒱_c) ≤ d, interior =
      Ω ∖ Ω_f(d). Runs do artigo (FNO2d, FNO_GNN, FNO_BipartiteGNN, FNO_SplitGNN N_base × mse/mae) e
      pisos grade, P1_nos, P0_elem, P1_mat; para cada d de --d: quinas, fronteira sem
      quinas, interior (disjuntas) e fronteira inteira -- L1_A/L2_A (% do B_ref em Ω),
      fração da área e do ∫e dA. Curvas acumuladas em d (histograma até --d-max).
      Padrão: d = R_in·θ_setor/N_A ≈ 0,2163 mm, --d-max 2, --n-bins 400, 30°.
      Saída: dados/regions.json, dados/regions_curves.npz.

  torque {theta-e,batch,scatter} [--loss L] [--archs ...] [--femm] [--first K]
      — torque pelo método de Arkkio (média do tensor de Maxwell na faixa de ar do entreferro,
      B por elemento), a referência do projeto, aplicado da mesma forma às predições e à
      REFERÊNCIA smooth (B suavizado do .ans no centróide), com o piso de cada arch (alvo
      de treino na reconstrução dela) e o gt (efeito da suavização), para as runs da loss
      escolhida (bateria bldc + FNO_SplitGNN; --archs filtra; Split = N_base, média das 3
      cópias do material do elemento). O FEMM só gera malha e .ans, em
      data/temp/torque_theta_e{,_batch}/ (--femm resolve).
      Saída: dados/torque/. Dados da tab:torque (608 amostras de teste):
      `torque scatter --n-per-chunk 32 --out resultados/BLDC_138x276/dados/torque/scatter_all`
      (uma vez por perda, --loss mse e --loss mae).

  saturation [N] [--knee-frac F ...] [--check-femm] — só o gabarito: curva B-H do aço
      lida do .ans (conferida igual em todas as amostras; interpolação do FEMM), |B| suavizado
      no centróide dos elementos de aço e μ_eff, pontos de operação e joelho.
      Saída: dados/saturation.json (curva B-H lida pela figura F6).

  timing [remesh|femm|infer|table|all] [--n-samples 50] — (Windows com FEMM e GPU) custo
      computacional com a MESMA malha nos dois lados (a geração da malha fora de todos os
      tempos), nas mesmas 50 amostras igualmente espaçadas do subset; runs MAE de FNO2d,
      FNO_GNN, FNO_BipartiteGNN e FNO_SplitGNN. Medianas entre amostras das medianas
      por amostra, com IQR:
        t_FEMM = duração do fkn.exe (solver) dentro do mi_analyze, por polling dos filhos do
                 femm.exe (o mi_analyze remalha com o triangle.exe -- modo remesh); inclui a
                 leitura da malha e a escrita do .ans pelo solver;
        t_pre  = .ans -> entrada codificada na GPU (read_mesh sem a coluna A, materiais, x_hw,
                 grafos, z-score + CPU -> GPU), conferido igual aos parsers; 1 + 5 rep.;
        t_inf  = forward + desnormalização (+ grade -> nós no FNO2d), lote 1; 3 aquec. + 10 rep.
      Varredura de lote até OOM (fora da tabela). Saída: dados/timing.json (a tab:cost sai
      de `python -m scripts.make_tables --tab cost`).

Subset: eval, regions, saturation, timing e torque usam o 'test' por padrão e aceitam
  --subset val; surface --pct usa o subset gravado pelo eval.

Execução (raiz do projeto):
  python -m scripts.postprocess eval [N_AMOSTRAS] [--subset test|val] [--out DIR]
  python -m scripts.postprocess surface IDX [LOSS]
  python -m scripts.postprocess surface --pct 50 [LOSS]
  python -m scripts.postprocess train-table
  python -m scripts.postprocess regions [N]
  python -m scripts.postprocess saturation [N]
  python -m scripts.postprocess timing [remesh|femm|infer|table|all]
  python -m scripts.postprocess torque theta-e|batch|scatter [--loss mae]
"""
import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from scripts.build_chunks_main import MAX_SAMPLES
from src.configs.datagen import DatagenConfig
from src.data_gen.parsers.ans_parsing import read_ans
from src.postprocess.fields import elem_to_nodes, mag, split_corner_values
from src.data_gen.parsers.split_layout import parse_split_smooth
from src.postprocess.inference import (INTERP_MODE, find_runs, find_split_runs,
                                       floor_nodes, load_model, load_set, predict, predict_split,
                                       to_torch_sample)
from src.postprocess.metrics import (R_EXT_MM, R_IN_MM, Accum, merge, pstats,
                                     surface_error_per_triangle, surface_values_p1)
from src.postprocess.regions import (BAND_UNIONS, BANDS, BandAccum, SeamGeometry, band_edges,
                                     band_points, interface_edges, omega_mask, region_geometry)
from src.postprocess.saturation import (MU_LABEL, SAT_EDGES, SAT_SETS, FemmBH, SatAccum,
                                        check_against_femm, parse_bh_curves, sat_report,
                                        steel_operating_points, weighted_percentile)
from src.postprocess.timing import (ARCH_STAGES, DEVICE, LAYOUT, POLL_S, check_analyze_remesh,
                                    check_mesh_vs_raw, check_preprocess, collate, encode_timed,
                                    femm_solve_timed_procs, hardware_info, iqr_stats,
                                    gpu_spinup, performance_cpus, preprocess_timed, set_affinity, time_batch,
                                    time_per_sample, to_torch)
from src.postprocess.torque import (cache_ok, cache_rec, femm_solve, gap,
                                    summarize_batch,
                                    parse_torque_sample, read_rows, sample_torques, scatter_ids,
                                    scatter_stats, select_batch_samples)
from src.postprocess.torque import thetas as torque_thetas
from src.postprocess.train_table import train_table
from src.postprocess.samples import (ANG_1, ANG_2, N_A, N_R, RAW_DIR, SUBSETS, design_rows,
                                     parse_smooth, sample_path, samples_with_subset)

DATASET   = DatagenConfig().dataset
ROOT_S    = Path('data/logs') / DATASET                              # logs da bateria bldc
N_SAMPLES = MAX_SAMPLES   # amostras do raw no dataset (as mesmas do build dos chunks)
OUT_ROOT  = Path('resultados') / DATASET
N_WORKERS = 12
GRID_ARCHS = ('FNO2d',)                # saída = grade H×W -> superfície por interseção
SURF_KINDS = ('grade', 'P1_nos', 'P0_elem')   # pisos: o gabarito em cada tipo de superfície
REF_RUN   = 'FNO_BipartiteGNN_mae'     # run que escolhe as amostras P50/P95 das figuras


def _mag_np(b):
    """|B| de [N,2] numpy."""
    return np.hypot(b[:, 0], b[:, 1])


def _surface_points(arch, lay, out_hw, yn, with_set=False):
    """Superfície discreta do modelo nos pontos de quadratura da superfície do FEMM:
    (|B|_modelo [Q], |B|_FEMM [Q], peso [Q] mm², triângulo [Q]).
      FNO2d  -> grade (constante na célula) por interseção célula ∩ triângulo;
      FNO_BipartiteGNN -> P0 (constante no elemento) na própria malha;
      demais -> P1 contínuo dos valores nodais na própria malha.
    with_set: acrescenta o conjunto de pontos ('overlay' ou 'mesh', mesma ordem de
    _quad_xy) -- coordenadas para as faixas por distância."""
    if arch in GRID_ARCHS:
        ov = lay['overlay']
        out = mag(out_hw.float().cpu()).ravel()[ov['cell']], ov['mag'], ov['w'], ov['tri']
        return (*out, 'overlay') if with_set else out
    mq = lay['mesh_quad']
    M, K = mq['mag'].shape
    yp = yn.double().cpu().numpy()
    if arch == 'FNO_BipartiteGNN':
        mm = np.repeat(_mag_np(yp)[:, None], K, axis=1)
    else:
        mm = surface_values_p1(lay['tri'], yp, mq['bary'])
    w = np.repeat((mq['area'] / K)[:, None], K, axis=1)
    out = mm.ravel(), mq['mag'].ravel(), w.ravel(), np.repeat(np.arange(M), K)
    return (*out, 'mesh') if with_set else out


def _floor_points(kind, lay, with_set=False):
    """O gabarito na própria representação (piso de cada tipo de superfície).
    with_set: acrescenta o conjunto de pontos ('overlay' ou 'mesh'), como _surface_points."""
    mq, ov = lay['mesh_quad'], lay['overlay']
    if kind == 'grade':
        yh = lay['vertex']['y_hw']
        out = np.hypot(yh[0], yh[1]).ravel()[ov['cell']], ov['mag'], ov['w']
        return (*out, 'overlay') if with_set else out
    M, K = mq['mag'].shape
    if kind == 'P1_nos':
        mm = surface_values_p1(lay['tri'], lay['vertex']['node_y'].astype(np.float64), mq['bary'])
    else:   # P0_elem: B suavizado no centróide (gabarito da FNO_BipartiteGNN)
        mm = np.repeat(_mag_np(lay['elem']['node_y'].astype(np.float64))[:, None], K, axis=1)
    out = mm.ravel(), mq['mag'].ravel(), np.repeat((mq['area'] / K)[:, None], K, axis=1).ravel()
    return (*out, 'mesh') if with_set else out


def _quad_xy(lay, xy):
    """Coordenadas (mm) dos pontos de quadratura de cada conjunto, na ordem de
    _surface_points / _floor_points: 'mesh' = bary · vértices do triângulo [M*K,2]
    (mesh_surface_quadrature), 'overlay' = grid_mesh_overlay['xy']."""
    bary = lay['mesh_quad']['bary'].astype(np.float64)               # [K,3]
    P = np.asarray(xy, np.float64)[lay['tri']]                         # [M,3,2]
    return dict(mesh=np.einsum('kj,mjd->mkd', bary, P).reshape(-1, 2),
                overlay=np.asarray(lay['overlay']['xy'], np.float64))


def _surface_kind(arch):
    return 'grade' if arch in GRID_ARCHS else 'P0_elem' if arch == 'FNO_BipartiteGNN' else 'P1_nos'


NODAL_COLS = ('MAE_pt', 'L2_pt', 'L1_area', 'L2_area')   # colunas nodal_* do .npz (T)


def _count_stats(v):
    """Mediana, mínimo, p5, p95 e máximo de uma contagem por amostra."""
    v = np.asarray(v)
    return dict(median=float(np.median(v)), min=int(v.min()), p5=float(np.percentile(v, 5)),
                p95=float(np.percentile(v, 95)), max=int(v.max()), n=int(v.size))


def _nodal_mag(arch, lay, yn):
    """|B| da saída do modelo nos nós [S]: FNO2d já interpolado por predict (modo da
    bateria), FNO_BipartiteGNN levada aos nós por elem_to_nodes, demais = saída nodal."""
    yp = yn.double().cpu().numpy()
    if arch == 'FNO_BipartiteGNN':
        yp = elem_to_nodes(lay, yp)
    return _mag_np(yp)


def run_eval(out_dir: Path, max_samples=None, subset='test'):
    """Erro de superfície (docs/claude/avaliacao.md §1): superfície discreta de cada
    modelo × superfície do FEMM (B suavizado P1 descontínuo); L1_A, L2_A, B_ref.
    Secundário: erro de |B| ponto a ponto nos nós (gabarito node_y do
    layout de vértices, área dual) -> runs[k]['nodal'] e floor_nodal (piso da grade: y_hw
    interpolado nos nós, floor_nodes); não substitui a superfície.
    Saída: eval_smooth.json (runs + floor_surface + floor_nodal) e eval_smooth_per_sample.npz
    (por run e por piso: [n_amostras, 2] = L1_A, L2_A em T; nodal_*: [n_amostras, 4] =
    NODAL_COLS em T)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = design_rows()
    samples = samples_with_subset(find_runs(ROOT_S)[('FNO2d', 'mse')], subset, max_samples, N_SAMPLES)
    runs = load_set(ROOT_S)
    for k, r in runs.items():
        print(f"  {k:26s} {r['run']} best ép.{r['epoch']}  superfície {_surface_kind(r['arch'])}"
              f"  interp {INTERP_MODE}")

    acc = {(k, sub): Accum() for k in runs for sub in SUBSETS}
    acc_floor = {(kd, sub): Accum() for kd in SURF_KINDS for sub in SUBSETS}
    acc_nodal = {(k, sub): Accum() for k in runs for sub in SUBSETS}
    acc_floor_nodal = {sub: Accum() for sub in SUBSETS}
    per = {k: [] for k in runs}
    per_floor = {kd: [] for kd in SURF_KINDS}
    per_nodal = {k: [] for k in runs}
    per_floor_nodal = []
    ids, subs = [], []
    n_nodes, n_elems = [], []          # estatística da malha

    groups = {}
    for name, sub, idx, p in samples:
        groups.setdefault(name, []).append((sub, idx, p))

    t0 = time.time()
    done = 0
    for gi, (name, items) in enumerate(groups.items()):
        t = time.time()
        with ProcessPoolExecutor(max_workers=min(N_WORKERS, len(items))) as ex:
            futs = [ex.submit(parse_smooth, p, rows[idx], with_elem=True, with_overlay=True)
                    for _, idx, p in items]
            for (sub, idx, p), f in zip(items, futs):
                lay = f.result()
                ts = to_torch_sample(lay)
                ids.append(idx)
                subs.append(sub)
                n_nodes.append(int(lay['vertex']['node_x'].shape[0]))
                n_elems.append(int(len(lay['tri'])))
                for kd in SURF_KINDS:
                    a = Accum()
                    a.add_surface(*_floor_points(kd, lay))
                    acc_floor[(kd, sub)] = merge([acc_floor[(kd, sub)], a])
                    r_ = a.report()
                    per_floor[kd].append((r_['L1_area'], r_['L2_area']))
                # nodal (secundário): gabarito e área dual do layout de vértices
                area_n = lay['vertex']['node_x'][:, 2].astype(np.float64)
                mag_tn = _mag_np(lay['vertex']['node_y'].astype(np.float64))
                a = Accum()
                a.add(mag(floor_nodes(ts)), mag_tn, area_n)
                acc_floor_nodal[sub] = merge([acc_floor_nodal[sub], a])
                r_ = a.report()
                per_floor_nodal.append(tuple(r_[c] for c in NODAL_COLS))
                for k, r in runs.items():
                    out_hw, yn = predict(r['arch'], r['model'], r['normalizer'], ts)
                    mm, mf, w, _ = _surface_points(r['arch'], lay, out_hw, yn)
                    a = Accum()
                    a.add_surface(mm, mf, w)
                    acc[(k, sub)] = merge([acc[(k, sub)], a])
                    r_ = a.report()
                    per[k].append((r_['L1_area'], r_['L2_area']))
                    a = Accum()
                    a.add(_nodal_mag(r['arch'], lay, yn), mag_tn, area_n)
                    acc_nodal[(k, sub)] = merge([acc_nodal[(k, sub)], a])
                    r_ = a.report()
                    per_nodal[k].append(tuple(r_[c] for c in NODAL_COLS))
                done += 1
        print(f'  [{gi + 1}/{len(groups)}] {name} ({items[0][0]})  {time.time() - t:.0f}s  '
              f'(amostras {done}, {(time.time() - t0) / 60:.1f} min)', flush=True)

    subs_arr = np.array(subs)
    present = [s for s in SUBSETS if (subs_arr == s).any()]

    def reports(getter):
        r = {sub: getter([sub]).report() for sub in present}
        r['total'] = getter(list(SUBSETS)).report()
        return r

    res = dict(n_samples=done, n_by_subset={s: int((subs_arr == s).sum()) for s in SUBSETS},
               metric='erro de superfície de |B| (superfície do modelo × FEMM P1 descontínuo)',
               runs={},
               floor_surface={kd: reports(lambda ss, kd=kd: merge([acc_floor[(kd, s)] for s in ss]))
                              for kd in SURF_KINDS})
    for k, r in runs.items():
        arr = np.array(per[k])
        res['runs'][k] = dict(
            arch=r['arch'], loss=r['loss'], run=r['run'], best_epoch=r['epoch'],
            surface_kind=_surface_kind(r['arch']),
            surface=reports(lambda ss, k=k: merge([acc[(k, s)] for s in ss])),
            per_sample_L1_A={sub: pstats(arr[subs_arr == sub, 0]) for sub in present})
    # nível secundário: erro nodal
    for k in runs:
        res['runs'][k]['nodal'] = reports(lambda ss, k=k: merge([acc_nodal[(k, s)] for s in ss]))
    res['floor_nodal'] = reports(lambda ss: merge([acc_floor_nodal[s] for s in ss]))
    res['nodal_metric'] = ('erro de |B| ponto a ponto nos nós (secundário): gabarito node_y do '
                           'layout de vértices, área dual do nó; FNO2d interpolado nos nós (modo da '
                           'bateria), FNO_BipartiteGNN -> nós por elem_to_nodes; piso = y_hw do gabarito '
                           f'interpolado nos nós ({INTERP_MODE})')
    # estatística da malha
    res['mesh_stats'] = {name: _count_stats(v) for name, v in (('n_nodes', n_nodes),
                                                               ('n_elems', n_elems))}

    np.savez_compressed(
        out_dir / 'eval_smooth_per_sample.npz', sample_idx=np.array(ids), subset=subs_arr,
        **{k: np.array(v) for k, v in per.items()},
        **{f'floor_{kd}': np.array(v) for kd, v in per_floor.items()},
        **{f'nodal_{k}': np.array(v) for k, v in per_nodal.items()},
        nodal_floor_grade=np.array(per_floor_nodal), nodal_columns=np.array(NODAL_COLS),
        n_nodes=np.array(n_nodes), n_elems=np.array(n_elems))
    (out_dir / 'eval_smooth.json').write_text(json.dumps(res, indent=2))
    print(f'\nsalvo em {out_dir} ({(time.time() - t0) / 60:.1f} min)')
    print(f'{done} amostras — erro de superfície, % de B_ref (L1_A / L2_A)')
    for k, v in res['runs'].items():
        g = v['surface']['total']
        print(f"  {k:26s} [{v['surface_kind']:7s}] L1 {g['L1_area_pct']:5.2f}%  "
              f"L2 {g['L2_area_pct']:5.2f}%  (B_ref {g['B_ref']:.4f} T)")
    for kd in SURF_KINDS:
        g = res['floor_surface'][kd]['total']
        print(f"  {'piso ' + kd:26s} [{kd:7s}] L1 {g['L1_area_pct']:5.2f}%  L2 {g['L2_area_pct']:5.2f}%")
    print(f'{done} amostras — [secundário] erro de |B| nos nós, % de B_ref nodal '
          f'(pontual MAE / L2 / L1_A / L2_A)')
    for k, v in res['runs'].items():
        g = v['nodal']['total']
        print(f"  {k:26s} pt {g['MAE_pt_pct']:5.2f}%  L2pt {g['L2_pt_pct']:5.2f}%  "
              f"L1 {g['L1_area_pct']:5.2f}%  L2 {g['L2_area_pct']:5.2f}%  (B_ref {g['B_ref']:.4f} T)")
    g = res['floor_nodal']['total']
    print(f"  {'piso grade (nós)':26s} pt {g['MAE_pt_pct']:5.2f}%  L2pt {g['L2_pt_pct']:5.2f}%  "
          f"L1 {g['L1_area_pct']:5.2f}%  L2 {g['L2_area_pct']:5.2f}%")
    print('malha (mediana / mín / p5 / p95 / máx):')
    for name, g in res['mesh_stats'].items():
        print(f"  {name:8s} {g['median']:.0f} / {g['min']} / {g['p5']:.0f} / {g['p95']:.0f} / {g['max']}")


def _floor_tri_idx(kind, lay):
    """Triângulo do FEMM de cada ponto de _floor_points(kind, lay) (mesma ordem)."""
    if kind == 'grade':
        return lay['overlay']['tri']
    M, K = lay['mesh_quad']['mag'].shape
    return np.repeat(np.arange(M), K)


def _eval_subset(per):
    """O subset ('test' ou 'val') avaliado pelo eval cujo .npz é `per` (um só por eval)."""
    subs = sorted(set(per['subset'].tolist()))
    if len(subs) != 1:
        raise ValueError(f'eval_smooth_per_sample.npz com subsets {subs} (esperado um só)')
    return subs[0]


def _pick_by_pct(per, q, ref_run=REF_RUN):
    """Amostra do percentil q do L1_A de superfície de ref_run no .npz do eval (subset do
    eval; np.percentile com method='lower') -> (idx, seleção)."""
    sub_name = _eval_subset(per)
    cand = np.flatnonzero(per['subset'] == sub_name)
    l1 = per[ref_run][:, 0]
    target = np.percentile(l1[cand], q, method='lower')
    pos = cand[np.argmin(np.abs(l1[cand] - target))]
    idx = int(per['sample_idx'][pos])
    return idx, dict(pct=float(q), ref_run=ref_run, subset=sub_name, n_candidates=int(len(cand)),
                     L1_A_surface_ref_T=float(l1[pos]))


SURFACE_REF_RUN = 'FNO2d_mae'                  # surface --pct: run que escolhe a amostra (--ref-run)


def _json_default(o):
    return o.tolist() if hasattr(o, 'tolist') else str(o)


def run_surface(sample_idx, loss, data_dir: Path, pct=None, eval_dir=None,
                ref_run=SURFACE_REF_RUN, vmax=None):
    """Erro no domínio em 1 amostra (artigo, "Pisos de representação e erro no domínio"):
    archs do artigo (REGIONS_ARCHS, só a loss dada), cada uma na sua superfície nativa
    (grade, P1_nos, P0_elem, P1_mat do N_base do Split), e o piso da grade.
      - Layout, Split e Ω exatamente como no regions (_regions_sample: parse_smooth +
        parse_split_smooth + regions.omega_mask); L1_A/L2_A/B_ref só em Ω.
      - Mapa: e_tri = surface_error_per_triangle (Σ e·w / Σ w por triângulo); fora de Ω em
        cinza claro, fora da escala.
      - vmax comum = p99 de e_tri das 4 archs em Ω, arredondado para cima em 0,01 T (ou vmax).
      - Conferências (JSON 'checks'): média de e_tri ponderada pela área em Ω × L1_A; L1_A/L2_A
        em Ω × o caminho do regions (BandAccum, regions_add_run).
    pct: amostra do percentil pct do L1_A de superfície de ref_run no .npz do eval (eval_dir).
    Saída: data_dir/<stem>.{json,npz} (lidos pelas figuras F3/F4 de scripts/make_figures)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    selection = None
    if pct is not None:
        per = np.load((eval_dir or OUT_ROOT / 'dados') / 'eval_smooth_per_sample.npz')
        sample_idx, selection = _pick_by_pct(per, pct, ref_run)
        print(f"P{pct:g} do L1_A de superfície de {ref_run} ({selection['subset']}, "
              f"{selection['n_candidates']} amostras, eval sem Omega): amostra {sample_idx} "
              f"(L1_A = {selection['L1_A_surface_ref_T']:.4f} T)")
    row = design_rows()[sample_idx]
    path = sample_path(sample_idx)
    print(f'amostra {sample_idx}: {path}')
    d_list, edges, _ = regions_setup()
    lay = _regions_sample(path, row, 30.0, edges, d_list)       # layouts + Split + Ω do regions
    xy, tri, in_omega = lay['xy'], lay['tri'], lay['in_omega']
    n_tri = len(tri)
    M, K = lay['mesh_quad']['mag'].shape
    P = xy[tri]
    area = 0.5 * np.abs((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
                        - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))
    runs = {k: r for k, r in _regions_runs().items() if r['loss'] == loss}
    ts = to_torch_sample(lay)
    st = regions_state(runs, edges, d_list)
    pos = regions_track(st, 'surface', sample_idx, lay)
    res = dict(sample_idx=sample_idx, loss=loss, n_tri=int(n_tri), n_tri_omega=int(in_omega.sum()),
               selection=selection,
               metric='erro de superfície de |B| em Ω (superfície nativa do modelo × FEMM P1); '
                      'L1_A, L2_A e B_ref só com os pontos de quadratura dos triângulos em Ω',
               omega=dict(applied=True, rule='regions.omega_mask (igual ao regions)', **lay['omega']),
               runs={}, erros={}, checks={})

    def _report(mm, mf, w, t_idx):
        keep = in_omega[t_idx]
        acc = Accum()
        acc.add_surface(mm[keep], mf[keep], w[keep])
        x = acc.report()
        e_tri = surface_error_per_triangle(n_tri, t_idx, mm, mf, w)
        den = np.bincount(t_idx, np.asarray(w, np.float64), minlength=n_tri)
        chk = dict(L1_A_from_e_tri_area=float((e_tri * area)[in_omega].sum() / area[in_omega].sum()),
                   L1_A_from_e_tri_sumw=float((e_tri * den)[in_omega].sum() / den[in_omega].sum()))
        chk['rel_diff_area'] = abs(chk['L1_A_from_e_tri_area'] / x['L1_area'] - 1)
        chk['rel_diff_sumw'] = abs(chk['L1_A_from_e_tri_sumw'] / x['L1_area'] - 1)
        return x, e_tri, chk

    E = {}
    for k, r in runs.items():
        a = r['arch']
        if a == 'FNO_SplitGNN':
            _, y_base = predict_split(r['model'], r['normalizer'], lay['split'])
            mm, mf, w, _ = _split_points(lay, y_base)
            t_idx = np.repeat(np.arange(M), K)
        else:
            out_hw, yn = predict(a, r['model'], r['normalizer'], ts)
            mm, mf, w, t_idx = _surface_points(a, lay, out_hw, yn)
        x, E[a], chk = _report(mm, mf, w, t_idx)
        regions_add_run(st, k, r, lay, pos)          # caminho do regions, independente
        xr = st['acc'][k].report()
        chk.update(regions_L1_A_pct=xr['total']['L1_area_pct'], regions_L2_A_pct=xr['total']['L2_area_pct'],
                   regions_B_ref=xr['B_ref_global'],
                   rel_diff_regions_L1=abs(xr['total']['L1_area_pct'] / x['L1_area_pct'] - 1))
        res['checks'][a] = chk
        res['erros'][a] = dict(surface_kind=_regions_kind(a), B_ref_T=x['B_ref'],
                               L1_A_T=x['L1_area'], L1_A_pct=x['L1_area_pct'],
                               L2_A_T=x['L2_area'], L2_A_pct=x['L2_area_pct'])
        res['runs'][a] = dict(run_dir=r['run_dir'], epoch=r['epoch'])
        print(f"  {a:22s} [{_regions_kind(a):7s}] em Omega: L1_A={x['L1_area']:.4f} T ({x['L1_area_pct']:.2f}%)  "
              f"L2_A={x['L2_area']:.4f} T ({x['L2_area_pct']:.2f}%)")
    # piso da representação em grade
    mm, mf, w = _floor_points('grade', lay)
    x, E_floor, chk = _report(mm, mf, w, _floor_tri_idx('grade', lay))
    res['checks']['piso_grade'] = chk
    res['floor_grade'] = dict(surface_kind='grade', B_ref_T=x['B_ref'],
                              L1_A_T=x['L1_area'], L1_A_pct=x['L1_area_pct'],
                              L2_A_T=x['L2_area'], L2_A_pct=x['L2_area_pct'])
    print(f"  {'piso grade':22s} [grade  ] em Omega: L1_A={x['L1_area']:.4f} T ({x['L1_area_pct']:.2f}%)  "
          f"L2_A={x['L2_area']:.4f} T ({x['L2_area_pct']:.2f}%)")

    # escala comum: p99 dos 4 mapas em Ω, para cima em 0,01 T
    archs = [a for a in REGIONS_ARCHS if a in E]
    p99 = float(np.percentile(np.concatenate([E[a][in_omega] for a in archs]), 99))
    vmax_auto = float(np.ceil(round(p99 * 100, 9)) / 100)
    vmax_used = vmax_auto if vmax is None else float(vmax)
    above = {a: dict(tri_frac=float((E[a][in_omega] > vmax_used).mean()),
                     area_frac=float(area[in_omega & (E[a] > vmax_used)].sum() / area[in_omega].sum()))
             for a in archs}
    res.update(vmax_T=vmax_used, vmax_rule=('--vmax (manual)' if vmax is not None else
                                            'p99 de e_tri das 4 archs em Ω, para cima em 0,01 T'),
               p99_T=p99, vmax_auto_T=vmax_auto, above_vmax=above)

    iface = interface_edges(tri, lay['elem_mat'])
    mq = lay['mesh_quad']
    B_ref_tri = surface_error_per_triangle(n_tri, np.repeat(np.arange(M), K), mq['mag'].ravel(),
                                           np.zeros(M * K), np.repeat((mq['area'] / K)[:, None], K, axis=1).ravel())
    stem = f'sample_{sample_idx:06d}_{loss}' + (f'_P{pct:g}' if pct is not None else '')
    (data_dir / f'{stem}.json').write_text(json.dumps(res, indent=1, default=_json_default))
    np.savez_compressed(data_dir / f'{stem}.npz', xy=xy, elems=tri, iface_edges=iface,
                        in_omega=in_omega, e_tri_floor_grade=E_floor, b_tri_ref=B_ref_tri,
                        **{f'e_tri_{a}': E[a] for a in E})

    crit = (f"P{pct:g} do L1_A de superfície de {ref_run} em {selection['subset']}" if selection
            else 'índice dado')
    print(f'\namostra {sample_idx} ({crit}); vmax = {vmax_used:.2f} T ({res["vmax_rule"].replace("Ω", "Omega")}; p99 = {p99:.4f} T)')
    for a in archs:
        c = res['checks'][a]
        print(f"  {a:22s} acima do vmax: {100 * above[a]['tri_frac']:.2f}% dos triângulos "
              f"({100 * above[a]['area_frac']:.2f}% da área) | e_tri x area vs L1_A: "
              f"{c['rel_diff_area']:.1e}, e_tri x sum_w: {c['rel_diff_sumw']:.1e}, regions: {c['rel_diff_regions_L1']:.1e}")
    print(f'dados: {data_dir / stem}.json/.npz')


SEAM_RAD = float(np.deg2rad(ANG_2 - ANG_1))                    # setor periódico (120°)
REGIONS_D_MM = (R_IN_MM * SEAM_RAD / N_A,)  # regions --d padrão: passo angular da grade no menor raio
REGIONS_D_MAX_MM, REGIONS_N_BINS = 2.0, 400  # curvas em d: bins de 0,005 mm (lin)
REGIONS_ARCHS = ('FNO2d', 'FNO_GNN', 'FNO_BipartiteGNN', 'FNO_SplitGNN')   # archs do artigo
REGIONS_FLOORS = ('grade', 'P1_nos', 'P0_elem', 'P1_mat')     # pisos dessas representações


def _split_points(lay, y_base):
    """Superfície do N_base do FNO_SplitGNN (P1 por material: em cada triângulo, interpolação
    linear das componentes das 3 cópias do material do elemento, ligadas pela Edge_aux, depois
    módulo; cópias do material de cada canto por fields.split_corner_values) nos pontos da malha:
    (|B| [M*K], |B|_FEMM [M*K], peso [M*K], 'mesh'). y_base [K_base,2]: saída N_base ou o
    gabarito elem_y do layout (piso P1_mat)."""
    mq = lay['mesh_quad']
    M, K = mq['mag'].shape
    V = split_corner_values(lay['split'], y_base)
    assert V.shape[0] == M
    mm = np.hypot(V[..., 0] @ mq['bary'].T, V[..., 1] @ mq['bary'].T)
    w = np.repeat((mq['area'] / K)[:, None], K, axis=1)
    return mm.ravel(), mq['mag'].ravel(), w.ravel(), 'mesh'


def _regions_kind(arch):
    return 'P1_mat' if arch == 'FNO_SplitGNN' else _surface_kind(arch)


def _regions_sample(path, row, ang_canto, edges, d_list, mask_omega=True):
    """Worker do regions: layouts (parse_smooth com overlay + parse_split_smooth), Ω
    (regions.omega_mask), Γ e 𝒱_c da malha completa e, para cada conjunto de pontos de
    quadratura ('mesh', 'overlay'), as distâncias dos pontos em Ω com a costura periódica
    (regions.SeamGeometry) e band_points -- uma vez por amostra, para todas as runs e pisos.
    mask_omega=False: Ω = malha inteira (validação contra o eval)."""
    ans = read_ans(path)
    lay = parse_smooth(path, row, with_elem=True, with_overlay=True, ans=ans)
    r_in = float(row['inner_diameter [mm]']) / 2
    r_ext = float(row['outer_diameter [mm]']) / 2
    lay['split'] = parse_split_smooth(path, r_in, r_ext, ang_1=ANG_1, ang_2=ANG_2, n_r=N_R,
                                      n_a=N_A, ans=ans)
    tri = lay['tri']
    M, K = lay['mesh_quad']['mag'].shape
    assert (lay['split']['cross_edge_index'][1].reshape(M, 3) == np.arange(M)[:, None]).all()
    t = time.perf_counter()
    xy = np.stack([ans.mesh.x, ans.mesh.y], axis=1).astype(np.float64)
    in_omega, omega = omega_mask(ans, row, xy, tri, r_in, r_ext, SEAM_RAD)
    if not mask_omega:
        in_omega[:] = True
    iface, corners = region_geometry(xy, tri, lay['elem_mat'], ang_canto)
    geo = SeamGeometry(xy, iface, corners, d_cap=edges[-1], seam_rad=SEAM_RAD)
    tri_of = dict(mesh=np.repeat(np.arange(M), K), overlay=lay['overlay']['tri'])
    bands = {}
    for name, pts in _quad_xy(lay, xy).items():
        keep = in_omega[tri_of[name]]
        d_f, d_q = geo.dist(pts[keep])
        bands[name] = band_points(d_f, d_q, edges, d_list, keep=keep)
    lay.update(xy=xy, iface=iface, corners=corners, in_omega=in_omega, omega=omega, bands=bands,
               band_viol=geo.max_viol, band_fallback=geo.n_fallback,
               n_copies=(geo.n_copies_seg, geo.n_copies_corner), t_bands=time.perf_counter() - t)
    lay['overlay'].pop('xy')          # só serviu às distâncias (memória no processo principal)
    curves = parse_bh_curves(ans.lines)  # curva B-H do aço (saturação; mesmo .ans já lido)
    lay['bh'] = (curves[0][1], curves[0][2]) if curves else None
    lay['bh_n_diff'] = sum(not (np.array_equal(c[1], curves[0][1]) and np.array_equal(c[2], curves[0][2]))
                           for c in curves)
    return lay


def _curves_npz(curves):
    """{chave: curves()} -> dict plano para np.savez ('<chave>__<campo>')."""
    out = {}
    for k, c in curves.items():
        for f, v in c.items():
            out[f'{k}__{f}'] = np.asarray(v)
    return out


def _regions_runs():
    """Runs do artigo: FNO2d, FNO_GNN e FNO_BipartiteGNN da bateria bldc + FNO_SplitGNN da bateria
    split, mse e mae (best.pth de cada)."""
    runs = {k: r for k, r in load_set(ROOT_S).items() if r['arch'] in REGIONS_ARCHS}
    for loss, d in find_split_runs(ROOT_S).items():
        model, normalizer, _, epoch = load_model(d)
        runs[f'FNO_SplitGNN_{loss}'] = dict(arch='FNO_SplitGNN', loss=loss, run=d.name,
                                            run_dir=str(d), model=model, normalizer=normalizer,
                                            epoch=int(epoch))
    order = [f'{a}_{l}' for a in REGIONS_ARCHS for l in ('mse', 'mae')]
    return {k: runs[k] for k in order}


def regions_setup(d_list=None, d_max=None, n_bins=REGIONS_N_BINS, bin_scale='lin', ang_canto=30.0,
                  subset='test', mask_omega=True):
    """Parâmetros do regions: (d_list ordenada, bordas dos bins, params do JSON)."""
    d_list = sorted({float(d) for d in (d_list or REGIONS_D_MM)})
    d_max = REGIONS_D_MAX_MM if d_max is None else float(d_max)
    edges = band_edges(d_list, d_max, n_bins, bin_scale)
    dr = (R_EXT_MM - R_IN_MM) / N_R
    params = dict(d_mm=d_list, d_default_mm=REGIONS_D_MM[0],
                  d_default_rule='R_IN_MM * (ANG_2 - ANG_1 em rad) / N_A (passo angular da grade '
                                 'no menor raio)',
                  d_max_mm=d_max, n_bins=n_bins, bin_scale=bin_scale, n_edges=int(len(edges)),
                  ang_canto_deg=ang_canto, subset=subset, grid_radial_step_mm=dr,
                  omega=('motor: malha menos os rótulos vacuum com r_rótulo < stator_inner/2 ou '
                         '> rotor_outer/2' if mask_omega else 'malha inteira (validação)'),
                  dist='euclidiana exata no plano (regions.SeamGeometry: _dist_to_segments + '
                       'cKDTree), com cópias de Γ e 𝒱_c giradas de ±120° (costura periódica)',
                  regioes='quinas: dist_q <= d; fronteira_sem_quinas: dist_f <= d < dist_q; '
                          'interior: dist_f > d; fronteira = quinas + fronteira_sem_quinas',
                  corte='por ponto de quadratura (elemento cortado pela faixa), sem subdivisão',
                  material='por rótulo (lay[elem_mat])')
    return d_list, edges, params


def regions_state(runs, edges, d_list, sat=False):
    """Estado acumulado do regions (somas + registros por amostra; pickle = checkpoint).
    sat: acumula também o erro no aço × |B| da referência (saturation.SatAccum, por run e
    piso; conjuntos SAT_SETS no 1º d da lista)."""
    return dict(acc={k: BandAccum(edges, d_list) for k in runs},
                acc_floor={kd: BandAccum(edges, d_list) for kd in REGIONS_FLOORS},
                pset={}, subs=[], idx=[], t_bands=[], t_add=[], viol=[], n_fb=0, omegas=[],
                n_pts={'mesh': 0, 'overlay': 0}, fig_done=False,
                sat=({k: SatAccum() for k in runs} | {'piso_' + kd: SatAccum() for kd in REGIONS_FLOORS}
                     if sat else None),
                bh=None, bh_n_diff=0)


def _sat_masks(lay, ps):
    """Máscaras dos conjuntos SAT_SETS nos pontos do conjunto ps ('mesh'/'overlay'), em cache
    no lay: aço (elem_mat == iron) em Ω e, para 'aco_int', na região interior (dist_f > d)
    do 1º d da lista."""
    cache = lay.setdefault('_sat_masks', {})
    if ps not in cache:
        from src.data_gen.motor_constants import MATERIAL_ID
        M, K = lay['mesh_quad']['mag'].shape
        tri_of = np.repeat(np.arange(M), K) if ps == 'mesh' else lay['overlay']['tri']
        bp = lay['bands'][ps]
        steel = (lay['elem_mat'][tri_of] == MATERIAL_ID['iron_1008']) & bp['keep']
        inter = np.zeros(len(steel), bool)
        inter[bp['keep']] = bp['reg'][0] == BANDS.index('interior')
        cache[ps] = dict(aco_int=steel & inter, aco=steel)
    return cache[ps]


def regions_track(st, sub, idx, lay):
    """Registros da amostra (saída do worker _regions_sample); retorna a posição dela."""
    st['subs'].append(sub)
    st['idx'].append(int(idx))
    st['t_bands'].append(lay['t_bands'])
    st['t_add'].append(0.0)
    st['viol'].append(lay['band_viol'])
    st['n_fb'] += lay['band_fallback']
    st['omegas'].append(lay['omega'])
    if st.get('sat') is not None and lay.get('bh') is not None:
        if st['bh'] is None:
            st['bh'] = lay['bh']
        st['bh_n_diff'] += lay['bh_n_diff'] + int(not (np.array_equal(lay['bh'][0], st['bh'][0])
                                                       and np.array_equal(lay['bh'][1], st['bh'][1])))
    for name, bp in lay['bands'].items():
        st['n_pts'][name] += int(bp['keep'].sum())
    return len(st['subs']) - 1


def regions_add_floors(st, lay, pos):
    """Pisos REGIONS_FLOORS da amostra nos acumuladores (pos = posição de regions_track)."""
    for kd in REGIONS_FLOORS:
        if kd == 'P1_mat':
            mm, mf, w, ps = _split_points(lay, lay['split']['elem_y'])
        else:
            mm, mf, w, ps = _floor_points(kd, lay, with_set=True)
        t = time.perf_counter()
        st['acc_floor'][kd].add(mm, mf, w, lay['bands'][ps])
        if st.get('sat') is not None:
            st['sat']['piso_' + kd].add(mm, mf, w, _sat_masks(lay, ps))
        st['t_add'][pos] += time.perf_counter() - t
        st['pset']['piso_' + kd] = ps


def regions_add_run(st, k, r, lay, pos):
    """Predição de 1 run (r de _regions_runs) em 1 amostra, acumulada; nada fica guardado."""
    if r['arch'] == 'FNO_SplitGNN':
        _, y_base = predict_split(r['model'], r['normalizer'], lay['split'])
        mm, mf, w, ps = _split_points(lay, y_base)
    else:
        out_hw, yn = predict(r['arch'], r['model'], r['normalizer'], to_torch_sample(lay))
        mm, mf, w, _, ps = _surface_points(r['arch'], lay, out_hw, yn, with_set=True)
    t = time.perf_counter()
    st['acc'][k].add(mm, mf, w, lay['bands'][ps])
    if st.get('sat') is not None:
        st['sat'][k].add(mm, mf, w, _sat_masks(lay, ps))
    st['t_add'][pos] += time.perf_counter() - t
    st['pset'][k] = ps


def regions_finalize(st, runs, params, d_list, subset, out_dir: Path, timing, extra=None):
    """JSON (sempre das somas acumuladas), curvas e tabela no terminal.
    timing: total_s, wall_s_per_sample, n_workers (+ campos do chamador); extra: campos
    acrescentados no topo do JSON (ex.: placeholder, índices, execução)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    acc, acc_floor, omegas = st['acc'], st['acc_floor'], st['omegas']
    subs_arr = np.array(st['subs'])
    ai = np.array([o['area_inner_mm2'] for o in omegas])
    ao = np.array([o['area_outer_mm2'] for o in omegas])
    res = dict(**(extra or {}),
               n_samples=len(st['subs']), n_by_subset={s: int((subs_arr == s).sum()) for s in SUBSETS},
               params=params, regions=list(BANDS) + list(BAND_UNIONS),
               note='by_d[d][região]: L1_A/L2_A normalizados pela área da região, em % do B_ref '
                    'GLOBAL em Ω; area_frac = área da região / área de Ω; L1_contrib_frac = fração '
                    'de ∫e dA total em Ω vinda da região. quinas, fronteira_sem_quinas e interior '
                    'são disjuntas (somam a área e o ∫e dA de Ω); fronteira = Ω_f inteira. Curvas '
                    'em d: regions_curves.npz.',
               omega=dict(
                   labels_inner=sorted({tuple(o['labels_inner']) for o in omegas}),
                   labels_outer=sorted({tuple(o['labels_outer']) for o in omegas}),
                   area_inner_mm2=[float(ai.min()), float(ai.max())],
                   area_outer_mm2=[float(ao.min()), float(ao.max())],
                   area_inner_exact_mm2=[float(min(o['area_inner_exact_mm2'] for o in omegas)),
                                         float(max(o['area_inner_exact_mm2'] for o in omegas))],
                   area_outer_exact_mm2=[float(min(o['area_outer_exact_mm2'] for o in omegas)),
                                         float(max(o['area_outer_exact_mm2'] for o in omegas))],
                   centroid_r_inner=[min(o['centroid_r_inner'][0] for o in omegas if o['centroid_r_inner']),
                                     max(o['centroid_r_inner'][1] for o in omegas if o['centroid_r_inner'])],
                   centroid_r_outer=[min(o['centroid_r_outer'][0] for o in omegas if o['centroid_r_outer']),
                                     max(o['centroid_r_outer'][1] for o in omegas if o['centroid_r_outer'])],
                   applied=params['omega'] != 'malha inteira (validação)'),
               timing=dict(**timing, bands_s_per_sample=float(np.mean(st['t_bands'])),
                           accum_s_per_sample=float(np.mean(st['t_add'])),
                           note='bands = Ω, Γ, 𝒱_c, distâncias e bins no worker (paralelo); accum = '
                                'BandAccum.add de todas as runs e pisos (processo principal); '
                                'wall = tempo total / nº de amostras'),
               checks=dict(max_dist_f_minus_dist_q_mm=float(max(st['viol'])),
                           n_points_shapely_fallback=int(st['n_fb']),
                           mean_points_in_omega_per_sample={k: v / len(st['subs'])
                                                            for k, v in st['n_pts'].items()}),
               runs={k: dict(arch=r['arch'], loss=r['loss'], run=r['run'], run_dir=r['run_dir'],
                             best_epoch=r['epoch'], surface_kind=_regions_kind(r['arch']),
                             point_set=st['pset'][k], **acc[k].report())
                     for k, r in runs.items()},
               floor_surface={kd: dict(point_set=st['pset']['piso_' + kd], **acc_floor[kd].report())
                              for kd in REGIONS_FLOORS})
    (out_dir / 'regions.json').write_text(json.dumps(res, indent=2))
    curves = {k: a.curves() for k, a in acc.items()}
    curves.update({'piso_' + kd: a.curves() for kd, a in acc_floor.items()})
    np.savez_compressed(out_dir / 'regions_curves.npz', keys=np.array(list(curves)),
                        d_marks=np.array(d_list), **_curves_npz(curves))

    print(f"\n{len(st['subs'])} amostras — erro de superfície por faixa, % do B_ref global em Ω "
          f'(L1_A / L2_A) [fração da área | fração do L1_A total]')
    cols = list(BANDS) + list(BAND_UNIONS)
    items_ = [(k, v) for k, v in res['runs'].items()] + \
             [('piso ' + kd, v) for kd, v in res['floor_surface'].items()]
    for d in d_list:
        print(f'  d = {d:g} mm')
        print(f"  {'':26s}" + ''.join(f'{n:>34s}' for n in cols) + '      total  B_ref')
        for k, v in items_:
            b = v['by_d'][f'{d:g}']
            print(f'  {k:26s}' + ''.join(
                f"{b[n]['L1_area_pct']:6.2f} /{b[n]['L2_area_pct']:6.2f} "
                f"[{b[n]['area_frac']:.3f}|{b[n]['L1_contrib_frac']:.3f}]".rjust(34) for n in cols)
                  + f"  {v['total']['L1_area_pct']:5.2f}/{v['total']['L2_area_pct']:5.2f}"
                    f"  {v['B_ref_global']:.4f}")
    tm = res['timing']
    print(f"tempo total {tm['total_s'] / 60:.1f} min; por amostra: faixas {tm['bands_s_per_sample']:.2f} s "
          f"(worker), acumulação {tm['accum_s_per_sample']:.2f} s, parede {tm['wall_s_per_sample']:.2f} s; "
          f"máx(dist_f - dist_q) = {res['checks']['max_dist_f_minus_dist_q_mm']:.2e} mm; "
          f"fallback {st['n_fb']} pontos")
    print(f"salvo em {out_dir / 'regions.json'}, {out_dir / 'regions_curves.npz'}")
    if st.get('sat') is not None:
        res['saturation'] = regions_saturation(st, runs, res, d_list, subset, out_dir, extra)
    return res


def regions_saturation(st, runs, res, d_list, subset, out_dir: Path, extra=None):
    """saturation_error.json: erro no aço × |B| da referência (SatAccum), 50
    intervalos de mesma área (sat_report), L1 em % do B_ref em Ω da mesma run; μ_eff(|B|)
    da curva B-H do .ans (FemmBH) e joelho (μ_eff = metade do máximo). Retorna o resumo das
    conferências."""
    bh = FemmBH(*st['bh'])
    knee = bh.knee(0.5)
    bref = {k: v['B_ref_global'] for k, v in res['runs'].items()}
    bref.update({'piso_' + kd: v['B_ref_global'] for kd, v in res['floor_surface'].items()})
    rep_ = {k: sat_report(a, bref[k]) for k, a in st['sat'].items()}
    b = np.round(np.arange(0.01, 2.6 + 1e-9, 0.01), 4)
    checks = dict(max_rel_diff_sum_w=max(r[s]['check']['rel_diff_sum_w'] for r in rep_.values() for s in SAT_SETS),
                  max_rel_diff_sum_ew=max(r[s]['check']['rel_diff_sum_ew'] for r in rep_.values() for s in SAT_SETS),
                  max_overflow_area_frac=max((r[s]['check']['overflow_area_frac'] or 0)
                                             for r in rep_.values() for s in SAT_SETS),
                  bh_curves_different_from_first=int(st['bh_n_diff']))
    out = dict(**{k: v for k, v in (extra or {}).items() if k in ('placeholder', 'sample_idx')},
               n_samples=len(st['subs']), subset=subset, d_interior_mm=float(d_list[0]),
               definicao=dict(conjuntos={'aco_int': 'pontos de quadratura no aço (iron) em Ω_int(d) '
                                                    '= dist_f > d, Ω = só o motor',
                                         'aco': 'todos os pontos de quadratura no aço (em Ω)'},
                              variavel='|B| da referência suavizada no ponto (|B|_FEMM da métrica de '
                                       'superfície)',
                              histograma=f'{len(SAT_EDGES) - 1} bins de 0,005 T em [0, 2,6] T + overflow',
                              intervalos='50 de mesma área de aço (na resolução dos bins); L1/L2 em % '
                                         'do B_ref global em Ω da mesma run (regions.json)'),
               bh=dict(B_T=bh.B_in.tolist(), H_A_m=bh.H_in.tolist(), n_repair=bh.n_repair,
                       mu_eff_curve=dict(B_T=b.tolist(), mu_eff=bh.mu_eff(b).tolist()), knee=knee),
               checks=checks,
               runs={k: dict(arch=r['arch'], loss=r['loss'], run_dir=r['run_dir'], best_epoch=r['epoch'],
                             B_ref_omega=bref[k], **rep_[k]) for k, r in runs.items()},
               floors={kd: dict(B_ref_omega=bref['piso_' + kd], **rep_['piso_' + kd]) for kd in REGIONS_FLOORS},
               hist=dict(edges_T=SAT_EDGES.tolist(),
                         sums={k: {s_: a.h[s_].tolist() for s_ in SAT_SETS} for k, a in st['sat'].items()}))
    (out_dir / 'saturation_error.json').write_text(json.dumps(out, indent=1))
    print(f"saturação: {out_dir / 'saturation_error.json'}; conferência hist × pontos: "
          f"Σw {checks['max_rel_diff_sum_w']:.1e}, Σe·w {checks['max_rel_diff_sum_ew']:.1e} (rel.); "
          f"overflow ≤ {checks['max_overflow_area_frac']:.1e}; joelho {knee.get('B_knee_T')}")
    return checks


def run_regions(out_dir: Path, max_samples=None, d_list=None, d_max=None,
                n_bins=REGIONS_N_BINS, bin_scale='lin', ang_canto=30.0, subset='test',
                mask_omega=True):
    """Erro de superfície por faixas de distância (docs/claude/avaliacao.md §2), elementos
    cortados: cada ponto de quadratura (malha ou overlay grade ∩ malha, os mesmos do eval) é
    atribuído pela SUA distância a Γ (arestas de interface) e a 𝒱_c (vértices de canto),
    com a costura periódica; só os pontos em Ω (motor sem os anéis de ar) entram.
    Runs do artigo (_regions_runs) e os pisos REGIONS_FLOORS: BandAccum (histogramas em d +
    regiões disjuntas por d da lista). Subset como no eval. mask_omega=False só para a
    validação (Ω = malha inteira). Saída: regions.json (tabela por d) e regions_curves.npz.
    Versão com memória controlada (lotes, checkpoint, retomada): scripts/run_postprocess.py,
    com as mesmas funções regions_*."""
    d_list, edges, params = regions_setup(d_list, d_max, n_bins, bin_scale, ang_canto, subset,
                                          mask_omega)
    print('parâmetros:', params)
    rows = design_rows()
    samples = samples_with_subset(find_runs(ROOT_S)[('FNO2d', 'mse')], subset, max_samples, N_SAMPLES)
    runs = _regions_runs()
    for k, r in runs.items():
        print(f"  {k:28s} {r['run_dir']} best ép.{r['epoch']}  superfície {_regions_kind(r['arch'])}")
    st = regions_state(runs, edges, d_list)
    groups = {}
    for name, sub, idx, p in samples:
        groups.setdefault(name, []).append((sub, idx, p))
    t0 = time.time()
    for gi, (name, items) in enumerate(groups.items()):
        with ProcessPoolExecutor(max_workers=min(N_WORKERS, len(items))) as ex:
            futs = [ex.submit(_regions_sample, p, rows[idx], ang_canto, edges, d_list, mask_omega)
                    for _, idx, p in items]
            for i, (sub, idx, p) in enumerate(items):
                lay = futs[i].result()
                futs[i] = None                # solta a amostra já consumida
                pos = regions_track(st, sub, idx, lay)
                regions_add_floors(st, lay, pos)
                for k, r in runs.items():
                    regions_add_run(st, k, r, lay, pos)
        print(f"  [{gi + 1}/{len(groups)}] {name}  (amostras {len(st['subs'])}, "
              f'{(time.time() - t0) / 60:.1f} min)', flush=True)
    t_total = time.time() - t0
    return regions_finalize(st, runs, params, d_list, subset, out_dir,
                            dict(total_s=float(t_total),
                                 wall_s_per_sample=float(t_total / len(st['subs'])),
                                 n_workers=N_WORKERS))


TORQUE_TMP = Path('data/temp')     # soluções FEMM das varreduras (torque_theta_e{,_batch}/)
TORQUE_WORKERS, TORQUE_FEMM_WORKERS = 6, 8
SWEEP_CACHE = 'femm_ref.json'      # registro da varredura theta-e (nome mantido: caches existentes)
THETA_E_N, THETA_E_SEED = 5, 0     # amostras padrão do theta-e (teste, 1 por faixa de 2 A)


def _torque_runs(loss, archs):
    """Runs da loss: bateria bldc (load_set) + FNO_SplitGNN da bateria split (best.pth);
    archs = None -> todas."""
    runs = load_set(ROOT_S, losses=(loss,))
    runs = {k: r for k, r in runs.items() if archs is None or r['arch'] in archs}
    if archs is None or 'FNO_SplitGNN' in archs:
        d = find_split_runs(ROOT_S)[loss]
        model, normalizer, _, epoch = load_model(d)
        runs[f'FNO_SplitGNN_{loss}'] = dict(arch='FNO_SplitGNN', loss=loss, run=d.name,
                                            run_dir=str(d), model=model, normalizer=normalizer,
                                            epoch=int(epoch))
    return runs


def _with_split(runs):
    """parse_torque_sample monta o layout da Split só se ela estiver entre as runs."""
    return any(r['arch'] == 'FNO_SplitGNN' for r in runs.values())


def _torque_sweep_dir(idx, work_dir=TORQUE_TMP):
    """Pasta da varredura θe de 1 amostra."""
    return Path(work_dir) / 'torque_theta_e' / f'sample_{idx:06d}'


def _femm_batch_one(idx, k, th, row, work_dir=TORQUE_TMP):
    """Resolve 1 ângulo do batch no FEMM (.ans + json do cache)."""
    d = Path(work_dir) / 'torque_theta_e_batch' / f'sample_{idx:06d}'
    gz, js = d / f'theta_{k:02d}.ans.gz', d / f'theta_{k:02d}.json'
    if gz.exists() and js.exists() and cache_ok(json.loads(js.read_text()), row):
        return
    tmp = Path(work_dir) / 'torque_theta_e_batch' / 'tmp' / f'{idx}_{k}'
    try:
        femm_solve(row, th, tmp, gz)
        js.write_text(json.dumps(cache_rec(row, th)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_torque(mode, out_dir: Path, loss='mae', archs=None, femm=False,
               idxs=None, n_theta=None, n_samples=80, n_per_chunk=8, limit=None,
               raw_dir=None, work_dir=None, subset='test', first=None,
               cache_only=False, workers=None):
    """Torque pelo método de Arkkio (média do tensor de Maxwell na faixa de ar do entreferro;
    referência do projeto), REFERÊNCIA = smooth (B suavizado do .ans no centróide, mesma
    fórmula das predições; docs/claude/avaliacao.md §3), para as
    runs da loss (bateria bldc + FNO_SplitGNN; archs filtra), com o piso de cada arch
    (target_elem_xy) e o gt (efeito da suavização).
      theta-e : varredura θe das amostras idxs (None = THETA_E_N amostras do TESTE do
                split.json da run de referência, 1 por faixa de 2 A, seed THETA_E_SEED);
      batch   : n_samples amostras do subset estratificadas por corrente × n_theta ângulos
                (first = só as `first` primeiras da seleção, placeholder); resumo
                summarize_batch (preds, pisos, suavização);
      scatter : torque das n_per_chunk primeiras amostras de cada chunk do subset.
    O FEMM só gera malha e .ans (femm = resolve as varreduras; caches com outra profundidade
    são ressolvidos).
    limit: só os primeiros `limit` ângulos (theta-e/batch) ou amostras (scatter) -- smoke.
    raw_dir: raw de onde vêm valid_designs.csv e os .ans (None: samples.RAW_DIR); work_dir:
    soluções FEMM e temporários (None: TORQUE_TMP).
    cache_only (batch): nunca chama o FEMM -- ângulos sem cache ou com cache inválido
    (profundidade) são pulados e registrados em meta['cache_skipped']; workers: processos de
    parse (None = TORQUE_WORKERS)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(raw_dir) if raw_dir is not None else RAW_DIR
    work_dir = Path(work_dir) if work_dir is not None else TORQUE_TMP
    rows = read_rows(raw_dir)
    runs = _torque_runs(loss, archs)
    split_run = find_runs(ROOT_S)[('FNO_BipartiteGNN', loss)]   # mesmo split em todas
    meta = dict(loss=loss, split_run=str(split_run), subset=subset,
                reference='smooth (B suavizado do .ans no centróide, mesma fórmula da faixa)',
                runs={r['arch']: dict(run_dir=r['run_dir'], best_epoch=r['epoch']) for r in runs.values()})
    pk = [f"pred_{r['arch']}" for r in runs.values()] + [f"floor_{r['arch']}" for r in runs.values()]
    n_work = workers or TORQUE_WORKERS
    mNm = lambda v: np.asarray(v) * 1e3
    if mode == 'theta-e':
        n_theta = n_theta or 24
        if idxs is None:
            idxs = select_batch_samples(split_run, rows, THETA_E_N, seed=THETA_E_SEED, subset='test')
            print(f'  theta-e: amostras do teste {idxs}', flush=True)
        for idx in idxs:
            row, sw = rows[idx], _torque_sweep_dir(idx, work_dir)
            th_all = torque_thetas(n_theta)
            cache = sw / SWEEP_CACHE
            refs = json.loads(cache.read_text()) if cache.exists() else []
            stale = cache.exists() and not all(cache_ok(r, row) for r in refs)
            if stale:
                print(f'  s{idx}: {SWEEP_CACHE} com outra profundidade (ou sem stack_length_mm) '
                      f'-> descartado, ressolvendo', flush=True)
            if femm or stale or not cache.exists():
                ref = []
                for k, th in enumerate(th_all):
                    femm_solve(row, th, sw / 'tmp', sw / 'raw' / f'theta_{k:03d}.ans.gz')
                    ref.append(cache_rec(row, th))
                cache.write_text(json.dumps(ref, indent=1))
            ref = json.loads(cache.read_text())[:limit]
            T = {'smooth': [], 'gt': [], **{k: [] for k in pk}}
            with ProcessPoolExecutor(n_work) as ex:
                futs = [ex.submit(parse_torque_sample, sw / 'raw' / f'theta_{k:03d}.ans.gz', row,
                                  _with_split(runs))
                        for k in range(len(ref))]
                for k, f in enumerate(futs):
                    t = sample_torques(f.result(), row, runs)
                    for kk in ['smooth', 'gt'] + pk:
                        T[kk].append(t[kk])
                    print(f"  s{idx} θe={ref[k]['theta_e_deg']:5.1f}°  ref {t['smooth'] * 1e3:8.1f}  "
                          f"gt {t['gt'] * 1e3:8.1f}  " + '  '.join(f'{kk} {t[kk] * 1e3:7.1f}' for kk in pk)
                          + ' mNm', flush=True)
            T = {k: np.array(v) for k, v in T.items()}
            rms = lambda x: float(np.sqrt(np.mean(np.square(x))) * 1e3)
            res = dict(sample_idx=idx, **meta, current_amplitude_A=float(row['current_amplitude [A]']),
                       rotor_phase_deg=float(row['rotor_phase [deg]']), gap_mm=list(gap(row)),
                       theta_e_deg=[r['theta_e_deg'] for r in ref], T_Nm={k: v.tolist() for k, v in T.items()},
                       rms_mNm={k: rms(v) for k, v in T.items()},
                       max_mNm={k: float(v.max() * 1e3) for k, v in T.items()},
                       min_mNm={k: float(v.min() * 1e3) for k, v in T.items()},
                       rms_err_vs_ref_mNm={k: rms(T[k] - T['smooth']) for k in ['gt'] + pk})
            (out_dir / f'theta_e_s{idx}_{loss}.json').write_text(json.dumps(res, indent=2))
            print(json.dumps(res['rms_err_vs_ref_mNm'], indent=1))
    elif mode == 'batch':
        n_theta = n_theta or 16
        ids = select_batch_samples(split_run, rows, n_samples, subset=subset)[:first]
        root = work_dir / 'torque_theta_e_batch'
        # com --femm, todos os ângulos (_femm_batch_one pula só os caches válidos); sem --femm,
        # só os caches existentes com outra profundidade são ressolvidos
        tasks = [(i, k, th) for i in ids for k, th in enumerate(torque_thetas(n_theta))]
        if not femm:
            jsons = {(i, k): root / f'sample_{i:06d}' / f'theta_{k:02d}.json' for i, k, _ in tasks}
            tasks = [(i, k, th) for i, k, th in tasks if jsons[i, k].exists()
                     and not cache_ok(json.loads(jsons[i, k].read_text()), rows[i])]
            if tasks:
                print(f'  {len(tasks)} cache(s) a ressolver (profundidade)', flush=True)
        skipped = []
        if cache_only:
            skipped = [dict(idx=int(i), k=int(k), motivo='cache inválido (profundidade)') for i, k, _ in tasks]
            skipped += [dict(idx=int(i), k=int(k), motivo='sem cache')
                        for i in ids for k in range(n_theta)
                        if not (root / f'sample_{i:06d}' / f'theta_{k:02d}.json').exists()]
            bad_set = {(d_['idx'], d_['k']) for d_ in skipped}
            tasks = []
            meta['cache_skipped'] = skipped
            if skipped:
                print(f'  --cache-only: {len(skipped)} ângulo(s) pulados: {skipped[:10]}', flush=True)
        if tasks:
            with ProcessPoolExecutor(TORQUE_FEMM_WORKERS) as ex:
                for f in [ex.submit(_femm_batch_one, i, k, th, rows[i], work_dir)
                          for i, k, th in tasks]:
                    f.result()
        res = {}
        with ProcessPoolExecutor(n_work) as ex:
            for n, i in enumerate(ids, 1):
                d = root / f'sample_{i:06d}'
                ks = [k for k in range(n_theta) if (d / f'theta_{k:02d}.json').exists()
                      and (not cache_only or (int(i), k) not in bad_set)][:limit]
                futs = [ex.submit(parse_torque_sample, d / f'theta_{k:02d}.ans.gz', rows[i],
                                  _with_split(runs))
                        for k in ks]
                cur = dict(theta_e_deg=[], smooth=[], gt=[], **{kk: [] for kk in pk})
                for k, f in zip(ks, futs):
                    ref = json.loads((d / f'theta_{k:02d}.json').read_text())
                    t = sample_torques(f.result(), rows[i], runs)
                    cur['theta_e_deg'].append(ref['theta_e_deg'])
                    for kk in ['smooth', 'gt'] + pk:
                        cur[kk].append(t[kk])
                row = rows[i]
                geom = {k: float(row[k]) for k in ('stator_outer_diameter [mm]', 'pole_thickness [mm]',
                                                   'pole_embrance', 'slot_Bs0 [mm]', 'slot_Bs1 [mm]',
                                                   'slot_Bs2 [mm]', 'rotor_inner_diameter [mm]')}
                res[i] = dict(curves=cur, I=float(row['current_amplitude [A]']),
                              rotor_phase=float(row['rotor_phase [deg]']), geom=geom)
                print(f'  [{n}/{len(ids)}] amostra {i}  {len(ks)} ângulos', flush=True)
                if limit and n >= limit:
                    break
        (out_dir / f'theta_e_batch_{loss}.json').write_text(json.dumps(dict(**meta, samples=res)))
        summ = summarize_batch(res)
        (out_dir / f'theta_e_batch_{loss}_summary.json').write_text(json.dumps({**meta, **summ}, indent=1))
        print(json.dumps({k: summ[k] for k in ('summary', 'floor', 'smoothing_effect')}, indent=1))
    elif mode == 'scatter':
        ids = scatter_ids(split_run, n_per_chunk, subset=subset)[:limit]
        out = dict(idx=[], T_smooth=[], T_gt=[], I=[], theta_e=[], rotor_phase=[], **{f'T_{kk}': [] for kk in pk})
        with ProcessPoolExecutor(n_work) as ex:
            for b in range(0, len(ids), 32):
                batch = ids[b:b + 32]
                futs = [ex.submit(parse_torque_sample, raw_dir / f'sample_{i:06d}.ans.gz', rows[i],
                                  _with_split(runs))
                        for i in batch]
                for i, f in zip(batch, futs):
                    t = sample_torques(f.result(), rows[i], runs)
                    r = rows[i]
                    out['idx'].append(i); out['T_gt'].append(t['gt']); out['T_smooth'].append(t['smooth'])
                    for kk in pk:
                        out[f'T_{kk}'].append(t[kk])
                    out['I'].append(float(r['current_amplitude [A]']))
                    out['theta_e'].append(float(r['current_angle [deg]']))
                    out['rotor_phase'].append(float(r['rotor_phase [deg]']))
                print(f"  {len(out['idx'])}/{len(ids)}", flush=True)
        S, G = mNm(out['T_smooth']), mNm(out['T_gt'])
        stats = {kk: scatter_stats(S, mNm(out[f'T_{kk}']), G) for kk in pk}
        stats['gt'] = scatter_stats(S, G, G)          # efeito da suavização
        (out_dir / f'scatter_{loss}.json').write_text(json.dumps(dict(**meta, stats=stats, **out), indent=1))
        print(json.dumps(stats, indent=1))
    print(f'salvo em {out_dir}')


def run_saturation(out_dir: Path, max_samples=None, knee_fracs=(0.5,),
                   check_femm=False, subset='test'):
    """Saturação do aço, só sobre o gabarito: curva B-H do .ans (conferida igual em todas
    as amostras), pontos de operação dos elementos de aço (|B| suavizado no centróide) e
    μ_eff; samples_fig_b = amostras P50 e de maior |B| médio no aço. Subset como no eval."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = design_rows()
    samples = samples_with_subset(find_runs(ROOT_S)[('FNO2d', 'mse')], subset, max_samples, N_SAMPLES)
    edges = np.linspace(0, 2.8, 141)
    hist = np.zeros(len(edges) - 1)
    all_b, all_w = [], []
    ids, mean_b, n_above = [], [], 0
    curve0, n_diff = None, 0
    t0 = time.time()
    with ProcessPoolExecutor(N_WORKERS) as ex:
        futs = [ex.submit(steel_operating_points, p, rows[idx]) for _, _, idx, p in samples]
        for (_, _, idx, p), f in zip(samples, futs):
            d = f.result()
            curves = d['curves']
            if curve0 is None:
                curve0 = curves[0]
            n_diff += sum(not (np.array_equal(c[1], curve0[1]) and np.array_equal(c[2], curve0[2]))
                          for c in curves)
            hist += np.histogram(np.clip(d['bmag'], 0, edges[-1] - 1e-9), edges, weights=d['area'])[0]
            all_b.append(d['bmag'].astype(np.float32)); all_w.append(d['area'].astype(np.float32))
            ids.append(idx)
            mean_b.append(float((d['bmag'] * d['area']).sum() / d['area'].sum()))
            n_above += int((d['bmag'] > curve0[1][-1]).sum())
    bh = FemmBH(curve0[1], curve0[2])
    b, w = np.concatenate(all_b).astype(float), np.concatenate(all_w).astype(float)
    knees = [bh.knee(fr) for fr in knee_fracs]
    p5, p50, p95 = (weighted_percentile(b, w, q) for q in (5, 50, 95))
    mean_b = np.array(mean_b)
    i50 = int(np.flatnonzero(mean_b == np.percentile(mean_b, 50, method='lower'))[0])
    imax = int(np.argmax(mean_b))
    res = dict(n_samples=len(ids), bh_curve=dict(name=curve0[0], B_T=curve0[1].tolist(),
                                                  H_A_m=curve0[2].tolist(), n_points=len(curve0[1])),
               bh_identical_all_samples=n_diff == 0, n_bh_blocks_different=int(n_diff),
               interpolation=('FEMM (xfemm CMMaterialProp::GetSlopes/GetH): inclinações por spline '
                              'cúbica natural (sistema tridiagonal), reparo por média móvel de 3 pontos '
                              'se algum trecho não for monótono, Hermite cúbico entre pontos, '
                              'extrapolação linear com a inclinação do último ponto'),
               n_repair=int(bh.n_repair), mu_label=MU_LABEL,
               knee=knees, knee_definition='menor B acima do pico de μ_eff em que μ_eff = frac·máx',
               operating_points=dict(n_elements=int(len(b)), area_mm2=float(w.sum()),
                                     p5_T=p5, p50_T=p50, p95_T=p95,
                                     mu_eff_at_p5=float(bh.mu_eff(np.array([p5]))[0]),
                                     mu_eff_at_p50=float(bh.mu_eff(np.array([p50]))[0]),
                                     mu_eff_at_p95=float(bh.mu_eff(np.array([p95]))[0])),
               above_last_bh_point=dict(B_last_T=float(curve0[1][-1]), n_elements=int(n_above),
                                        note='contagem apenas; o máximo de |B| não é usado como resultado'),
               hist=dict(edges_T=edges.tolist(), area_mm2=hist.tolist()),
               samples_fig_b=dict(P50_mean_B_steel=dict(sample_idx=ids[i50], mean_B_T=float(mean_b[i50])),
                                  max_mean_B_steel=dict(sample_idx=ids[imax], mean_B_T=float(mean_b[imax]))))
    if check_femm:
        d = steel_operating_points(sample_path(ids[0]), rows[ids[0]])
        res['femm_check'] = dict(sample_idx=ids[0], **check_against_femm(sample_path(ids[0]), bh,
                                                                          d['cen'], d['bmag']))
    (out_dir / 'saturation.json').write_text(json.dumps(res, indent=2))
    print(f"{len(ids)} amostras ({(time.time() - t0) / 60:.1f} min) — curva B-H igual em todas: "
          f"{n_diff == 0}; reparos {bh.n_repair}; joelho(s): "
          + ', '.join(f"{100 * k['frac']:.0f}% -> {k['B_knee_T']:.4f} T" for k in knees))
    print(f'aço: |B| p5/p50/p95 = {p5:.3f}/{p50:.3f}/{p95:.3f} T; acima do último ponto '
          f'({curve0[1][-1]} T): {n_above} elementos')
    if check_femm:
        print('conferência × FEMM:', res['femm_check'])
    print(f"salvo em {out_dir / 'saturation.json'}")


TIMING_WORK = Path('data/temp/postprocess/timing')
MEM_FRACTION = 0.95      # VRAM dedicada liberada ao alocador (Windows/WDDM: OOM real)


def _merge_json(path: Path, key, value):
    d = json.loads(path.read_text()) if path.exists() else {}
    d[key] = value
    path.write_text(json.dumps(d, indent=2))


TIMING_ARCHS = ('FNO2d', 'FNO_GNN', 'FNO_BipartiteGNN', 'FNO_SplitGNN')
TIMING_DEFS = dict(
    t_femm='duração do processo fkn.exe (solver) disparado pelo mi_analyze, por polling dos filhos '
           'do femm.exe; inclui a leitura da malha e a escrita do .ans pelo solver. Fora: abrir/'
           'fechar o FEMM, geometria, mi_createmesh, triangle.exe (o mi_analyze remalha), ler o .ans',
    t_pre='.ans resolvido -> entrada codificada na GPU: read_mesh (sem converter a coluna A; os '
          'bytes de A estão nas mesmas linhas e são lidos do disco), materiais, x_hw (malha -> '
          'grade), grafos da arch e encode (_prepare: CPU -> GPU + z-score, cuda.synchronize). '
          'Fora: malha, read_solution (coluna A). Soma das etapas de arch_stages + encode, por '
          'repetição; mediana das repetições por amostra',
    t_inf='best.pth, torch.inference_mode, lote 1: forward + desnormalização (+ grade -> nós no '
          'FNO2d), cuda.synchronize antes e depois; mediana das repetições por amostra',
    agregacao='mediana entre amostras das medianas por amostra (IQR entre amostras); média e '
              'desvio padrão só para registro')


def _timing_runs(loss='mae', archs=TIMING_ARCHS):
    """{run_key: dict(arch, loss, run, run_dir, model, normalizer, epoch)}: bateria bldc +
    FNO_SplitGNN (bateria split), uma run por arch na loss dada."""
    found = find_runs(ROOT_S)
    out = {}
    for arch in archs:
        d = find_split_runs(ROOT_S)[loss] if arch == 'FNO_SplitGNN' else found[(arch, loss)]
        model, nrm, cfg, ep = load_model(d)
        assert cfg['arch'] == arch, (d, cfg['arch'])
        out[f'{arch}_{loss}'] = dict(arch=arch, loss=loss, run=d.name, run_dir=str(d),
                                     model=model, normalizer=nrm, epoch=int(ep))
    return out


def _timing_pick(n, subset):
    """n amostras igualmente espaçadas do subset (as mesmas para t_FEMM, t_pre e t_inf)."""
    samples = samples_with_subset(find_runs(ROOT_S)[('FNO2d', 'mse')], subset, None, N_SAMPLES)
    return [samples[i] for i in np.linspace(0, len(samples) - 1, n).round().astype(int)]


def _med(recs, key):
    return float(np.median([r[key] for r in recs]))


def _ms_stats(v_s):
    return iqr_stats(1e3 * np.asarray(v_s, dtype=np.float64))


def _timing_remesh(out_json, subset, reps, cpus=None):
    """O mi_analyze remalha? (1ª amostra do subset; check_analyze_remesh)."""
    _, _, idx, raw_gz = _timing_pick(1, subset)[0]
    print(f'remalha: amostra {idx}, {reps} repetições', flush=True)
    res = check_analyze_remesh(design_rows()[idx], raw_gz, TIMING_WORK / 'remesh', reps, cpus)
    res['sample_idx'] = int(idx)
    _merge_json(out_json, 'remesh_check', res)
    print(f"  remalha: {res['remeshes']} | medianas (ms): "
          + ', '.join(f'{k} {v:.0f}' for k, v in res['mediana_ms'].items()), flush=True)
    return res


def _timing_femm(out_json, n, runs, subset, pre_warmup, pre_reps, cpus=None):
    """t_FEMM (fkn.exe) + t_pre por etapa (pre_warmup + pre_reps por amostra) nas n amostras;
    confere malha/A × raw, os processos do mi_analyze e as entradas × parsers."""
    import gzip as _gz
    rows = design_rows()
    pick = _timing_pick(n, subset)
    rec, checks = [], []
    for n_, (_, _, idx, raw_gz) in enumerate(pick):
        row = rows[idx]
        r_in, r_ext = float(row['inner_diameter [mm]']) / 2, float(row['outer_diameter [mm]']) / 2
        d = TIMING_WORK / f's{idx:06d}'
        tm, info, ans = femm_solve_timed_procs(row, d, cpus)
        reps = []
        for k in range(pre_warmup + pre_reps):
            tp, arrays, (nodes, elems) = preprocess_timed(ans, r_in, r_ext, ANG_1, ANG_2, N_R, N_A)
            te, tparts = encode_timed(runs, arrays)
            if k >= pre_warmup:
                tot = {a: sum(tp[st] for st in ARCH_STAGES[a]) + te[a] for a in te}
                reps.append(dict(stage=tp, encode=te, parts=tparts, total=tot))
        pre_stage = {st: _med([r['stage'] for r in reps], st) for st in reps[0]['stage']}
        encode = {a: _med([r['encode'] for r in reps], a) for a in reps[0]['encode']}
        parts = {p: _med([r['parts'] for r in reps], p) for p in reps[0]['parts']}
        pre_total = {a: _med([r['total'] for r in reps], a) for a in reps[0]['total']}
        # conferências (fora do cronômetro), sobre as entradas da última repetição
        gz = d / 'model.ans.gz'
        with open(ans, 'rb') as fi, _gz.open(gz, 'wb') as fo:
            shutil.copyfileobj(fi, fo)
        ans_data = read_ans(gz)
        ref = parse_smooth(gz, row, with_elem=True, ans=ans_data)
        ref['split'] = parse_split_smooth(gz, r_in, r_ext, ANG_1, ANG_2, N_R, N_A, ans=ans_data)
        eq = check_preprocess(arrays, ref)
        chk = dict(sample_idx=idx, **check_mesh_vs_raw(nodes, elems, raw_gz),
                   preproc_equal_parsers=all(eq.values()),
                   preproc_mismatch=[k for k, v in eq.items() if not v],
                   n_triangle=info['n_triangle'], n_fkn=info['n_fkn'],
                   femm_procs_ok=bool(info['n_triangle'] == 2 and info['n_fkn'] == 1),
                   children_affinity_ok=info['children_affinity_ok'])
        checks.append(chk)
        rec.append(dict(sample_idx=idx, n_nodes=chk['n_nodes'], n_elems=chk['n_elems'],
                        n_split_copies=int(arrays['split']['elem_L'][0]), femm=tm, femm_info=info,
                        pre_stage=pre_stage, encode=encode, encode_parts=parts, pre_total=pre_total))
        del ref, ans_data, arrays
        shutil.rmtree(d, ignore_errors=True)
        print(f"  [{n_ + 1}/{len(pick)}] amostra {idx}: nós={chk['n_nodes']}  mi_analyze "
              f"{tm['mi_analyze'] * 1e3:.0f} ms = triangle×{info['n_triangle']} {tm['triangle'] * 1e3:.0f} "
              f"+ fkn {tm['fkn'] * 1e3:.0f} + resto {tm['closure'] * 1e3:.0f} | pré "
              + ' '.join(f"{a.replace('FNO_', '')[:10]} {v * 1e3:.0f}" for a, v in pre_total.items())
              + f" ms | malha=raw:{chk['mesh_equal_raw']} |ΔA|={chk['max_abs_dA_vs_raw']} "
              f"entradas=parsers:{chk['preproc_equal_parsers']} poll {info['poll_ms']['median']:.1f}/"
              f"{info['poll_ms']['max']:.1f} ms", flush=True)
    res = dict(
        n_samples=len(rec), subset=subset, sample_idx=[r['sample_idx'] for r in rec],
        pre_warmup=pre_warmup, pre_reps=pre_reps, definitions=TIMING_DEFS,
        t_femm_key='fkn', poll_s_target=POLL_S,
        poll_interval_ms=dict(median=float(np.median([r['femm_info']['poll_ms']['median'] for r in rec])),
                              p99_max=float(max(r['femm_info']['poll_ms']['p99'] for r in rec)),
                              max=float(max(r['femm_info']['poll_ms']['max'] for r in rec)),
                              frac_above_10ms=float(np.mean([r['femm_info']['poll_ms']['frac_above_10ms'] for r in rec]))),
        femm_ms={k: _ms_stats([r['femm'][k] for r in rec]) for k in rec[0]['femm']},
        pre_stage_ms={k: _ms_stats([r['pre_stage'][k] for r in rec]) for k in rec[0]['pre_stage']},
        encode_ms={a: _ms_stats([r['encode'][a] for r in rec]) for a in rec[0]['encode']},
        encode_parts_ms={p: _ms_stats([r['encode_parts'][p] for r in rec]) for p in rec[0]['encode_parts']},
        pre_total_ms={a: _ms_stats([r['pre_total'][a] for r in rec]) for a in rec[0]['pre_total']},
        arch_stages={a: list(ARCH_STAGES[a]) for a in rec[0]['pre_total']},
        runs={k: dict(arch=r['arch'], loss=r['loss'], run=r['run']) for k, r in runs.items()},
        n_mesh_equal_raw=sum(c['mesh_equal_raw'] for c in checks),
        max_abs_dA_vs_raw=max((c['max_abs_dA_vs_raw'] or 0.0) for c in checks),
        all_preproc_equal_parsers=all(c['preproc_equal_parsers'] for c in checks),
        n_femm_procs_ok=sum(c['femm_procs_ok'] for c in checks),
        n_children_affinity_ok=sum(bool(c['children_affinity_ok']) for c in checks),
        n_nodes=iqr_stats([r['n_nodes'] for r in rec]), n_elems=iqr_stats([r['n_elems'] for r in rec]),
        checks=checks, per_sample=rec)
    _merge_json(out_json, 'femm_preproc', res)


def _timing_infer(out_json, runs, n, subset, n_warmup, n_reps, sweep, sweep_warmup, sweep_reps,
                  max_batch, spinup_s=2.0):
    """t_inf de lote 1 nas mesmas n amostras (entradas do preprocess_timed sobre o .ans.gz do
    raw -- malha e A idênticos aos do FEMM, conferido no femm_preproc); varredura de lote
    (potências de 2 até OOM ou max_batch, amostras repetidas ciclicamente; fora da tabela)."""
    rows = design_rows()
    pick = _timing_pick(n, subset)
    idxs = [int(x[2]) for x in pick]
    if out_json.exists():
        fp = json.loads(out_json.read_text()).get('femm_preproc')
        if fp and fp.get('sample_idx') != idxs:
            raise RuntimeError('amostras do infer diferentes das do femm_preproc')
    lays = sorted({LAYOUT[r['arch']] for r in runs.values()})
    ts = {l: [] for l in lays}
    for _, _, idx, raw_gz in pick:
        row = rows[idx]
        r_in, r_ext = float(row['inner_diameter [mm]']) / 2, float(row['outer_diameter [mm]']) / 2
        _, arrays, _ = preprocess_timed(raw_gz, r_in, r_ext, ANG_1, ANG_2, N_R, N_A)
        for l in lays:
            ts[l].append(to_torch(arrays[l]))
        del arrays
    torch.cuda.set_per_process_memory_fraction(MEM_FRACTION, 0)
    for r in runs.values():
        r['model'].to('cpu')
    torch.cuda.empty_cache()
    res = dict(n_samples=len(idxs), subset=subset, sample_idx=idxs, n_warmup=n_warmup,
               n_reps=n_reps, input_from='preprocess_timed sobre o .ans.gz do raw',
               mem_fraction_limit=MEM_FRACTION, sweep=sweep, sweep_warmup=sweep_warmup,
               sweep_reps=sweep_reps, max_batch_tried=max_batch, gpu_spinup_s=spinup_s, runs={})
    for k, r in runs.items():
        arch, lay = r['arch'], LAYOUT[r['arch']]
        r['model'].to(DEVICE).eval()
        torch.cuda.empty_cache()
        gpu_spinup(spinup_s)            # clock da GPU fora do repouso (sem o modelo)
        per, peak = time_per_sample(arch, r, ts[lay], n_warmup, n_reps)
        med = {p: [float(np.median(x[p])) for x in per] for p in per[0]}
        out = dict(arch=arch, loss=r['loss'], run=r['run'],
                   batch1=dict(ms=iqr_stats(med['total']), peak_mem_gib=peak),
                   per_sample_median_ms=med['total'], per_sample_reps_ms=[x['total'] for x in per])
        if arch == 'FNO2d':
            out['batch1_parts'] = {p: dict(ms=iqr_stats(med[p]), per_sample_median_ms=med[p])
                                   for p in ('grid', 'interp')}
        b1 = out['batch1']['ms']
        print(f"  {k:28s} lote 1: mediana {b1['median']:.2f} ms (IQR {b1['iqr']:.2f}, "
              f"mín {b1['min']:.2f}, máx {b1['max']:.2f}), pico {peak:.2f} GiB"
              + (f" | grade {out['batch1_parts']['grid']['ms']['median']:.2f} + interp "
                 f"{out['batch1_parts']['interp']['ms']['median']:.2f} ms" if arch == 'FNO2d' else ''),
              flush=True)
        sizes, bmax, b = {}, 1, 2
        while sweep and b <= max_batch:
            try:
                rr = time_batch(arch, r, collate([ts[lay][i % len(idxs)] for i in range(b)], lay),
                                sweep_warmup, sweep_reps)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                break
            rr['ms_per_sample_median'] = rr['ms']['median'] / b
            sizes[str(b)], bmax = rr, b
            print(f"      lote {b:3d}: {rr['ms']['median']:.1f} ms ({rr['ms_per_sample_median']:.2f} ms/amostra), "
                  f"pico {rr['peak_mem_gib']:.2f} GiB", flush=True)
            torch.cuda.empty_cache()
            b *= 2
        out.update(batch_sweep=sizes, batch_max=bmax,
                   batch_max_ms_per_sample=(sizes[str(bmax)]['ms_per_sample_median'] if bmax > 1
                                            else b1['median']))
        r['model'].to('cpu')
        torch.cuda.empty_cache()
        res['runs'][k] = out
    _merge_json(out_json, 'inference', res)


def run_timing(what, out_dir: Path, n=50, n_warmup=3, n_reps=10, pre_warmup=1, pre_reps=5,
               sweep=True, sweep_warmup=10, sweep_reps=100, max_batch=512, subset='test',
               loss='mae', archs=TIMING_ARCHS, remesh_reps=3, cpu_affinity='pcores',
               spinup_s=2.0):
    """Custo computacional: remalha | FEMM (fkn.exe) + pré-processamento | inferência ('table'
    não mede nada: a tab:cost sai de make_tables --tab cost).
    cpu_affinity='pcores': este processo e o femm.exe (triangle/fkn herdam) só nos núcleos P
    (CPU híbrida: nos núcleos E o lançamento de kernels e o numpy ficam ~1,6-1,8× mais lentos
    e o Windows alterna a thread entre os dois -- tempos bimodais); 'none' = sem afinidade."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / 'timing.json'
    cpus = performance_cpus() if cpu_affinity == 'pcores' else None
    if what != 'table':
        if cpus is not None:
            set_affinity(cpus)
        _merge_json(out_json, 'cpu_affinity', dict(mode=cpu_affinity, cpus=cpus,
                    applies_to='processo Python (t_pre, t_inf) e femm.exe -> triangle.exe/fkn.exe'))
    if what in ('remesh', 'all'):
        _timing_remesh(out_json, subset, remesh_reps, cpus)
    runs = _timing_runs(loss, archs) if what in ('femm', 'infer', 'all') else None
    if what in ('femm', 'all'):
        _timing_femm(out_json, n, runs, subset, pre_warmup, pre_reps, cpus)
    if what in ('infer', 'all'):
        _timing_infer(out_json, runs, n, subset, n_warmup, n_reps, sweep, sweep_warmup,
                      sweep_reps, max_batch, spinup_s)
    if what != 'table':
        _merge_json(out_json, 'hardware', hardware_info())
    print(f'salvo em {out_json}; tabela: python -m scripts.make_tables --tab cost')


def run_train_table(out_dir: Path):
    """Tabela de treinamento: só leitura dos logs das runs de find_runs(ROOT_S)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = dict(find_runs(ROOT_S))
    runs.update({('FNO_SplitGNN', l): d for l, d in find_split_runs(ROOT_S).items()})
    res = train_table(runs)
    (out_dir / 'train_table.json').write_text(json.dumps(res, indent=2))
    f = lambda v, fmt: 'null' if v is None else format(v, fmt)
    print(f"{'run':26s} {'params':>10s} {'trein.':>10s} {'GPU GiB':>7s} {'ép. s':>6s} "
          f"{'trein s':>7s} {'aval s':>6s} {'métr s':>6s} {'total h':>7s} {'best':>5s} "
          f"{'últ.':>5s}  parada  hardware")
    for k, r in res['runs'].items():
        print(f"{k:26s} {f(r['n_params_real'], ',d'):>10s} {f(r['n_params_trainable_real'], ',d'):>10s} "
              f"{f(r['gpu_peak_mem_gib'], '.2f'):>7s} {f(r['median_epoch_time_s'], '.2f'):>6s} "
              f"{f(r['median_train_time_s'], '.2f'):>7s} {f(r['median_eval_time_s'], '.2f'):>6s} "
              f"{f(r['median_metric_time_s'], '.2f'):>6s} "
              f"{f(None if r['wall_time_s'] is None else r['wall_time_s'] / 3600, '.2f'):>7s} "
              f"{f(r['best_epoch'], 'd'):>5s} {f(r['last_epoch'], 'd'):>5s}  {r['stop_reason']}  "
              f"{r['hardware']['gpu_name'] or r['hardware']['device']} "
              f"(torch {r['hardware']['torch_version']}, CUDA {r['hardware']['cuda_version']}, "
              f"cuDNN {r['hardware']['cudnn_version']})")
    if res['missing']:
        print('campos ausentes (null):')
        for k, m in res['missing'].items():
            print(f'  {k}: {", ".join(m)}')
    print(f"salvo em {out_dir / 'train_table.json'}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Executável do pós-processamento (código em src/postprocess/) -- só gabarito SMOOTH.')
    sp = ap.add_subparsers(dest='cmd', required=True)
    SUBSET_ARG = dict(default='test', choices=SUBSETS,
                      help="chunks avaliados: 'test' (padrão, fora do treino) ou 'val' (parada/best.pth)")
    p_eval = sp.add_parser('eval', help='bateria bldc x gabarito smooth (+ pisos)')
    p_eval.add_argument('n', nargs='?', type=int, default=None, help='nº de amostras (default: todas)')
    p_eval.add_argument('--out', type=Path, default=OUT_ROOT / 'dados', help='diretório de saída')
    p_eval.add_argument('--subset', **SUBSET_ARG)
    p_sur = sp.add_parser('surface', help='erro no domínio (Omega) das 4 archs do artigo em 1 amostra: '
                                          'dados (.json/.npz) das figuras F3/F4')
    p_sur.add_argument('idx', nargs='?', default=None,
                       help='índice da amostra no raw (com --pct: omitir; pode receber a LOSS)')
    p_sur.add_argument('loss', nargs='?', default=None, choices=('mse', 'mae'))
    p_sur.add_argument('--pct', type=float, default=None,
                       help='percentil P do L1_A de superfície da --ref-run no .npz do eval')
    p_sur.add_argument('--ref-run', default=SURFACE_REF_RUN,
                       help=f'run (chave do .npz do eval) que escolhe a amostra com --pct (default {SURFACE_REF_RUN})')
    p_sur.add_argument('--vmax', type=float, default=None,
                       help='topo da escala de cor em T (default: p99 dos 4 mapas em Omega, para cima em 0,01 T)')
    p_sur.add_argument('--eval-data', type=Path, default=OUT_ROOT / 'dados',
                       help='diretório com eval_smooth_per_sample.npz (para --pct)')
    p_sur.add_argument('--data', type=Path, default=OUT_ROOT / 'dados' / 'surface_error')
    p_rg = sp.add_parser('regions', help='erro de superfície por faixas de distância (quinas/fronteira/interior)')
    p_rg.add_argument('n', nargs='?', type=int, default=None, help='nº de amostras (default: todas)')
    p_rg.add_argument('--d', type=float, nargs='+', default=list(REGIONS_D_MM),
                      help=f'larguras de faixa da tabela, mm (default: {REGIONS_D_MM[0]:.4f} = '
                           f'passo angular da grade no menor raio)')
    p_rg.add_argument('--d-max', type=float, default=REGIONS_D_MAX_MM,
                      help=f'maior d das curvas, mm (default: {REGIONS_D_MAX_MM})')
    p_rg.add_argument('--n-bins', type=int, default=REGIONS_N_BINS,
                      help=f'bins de distância até d-max (default: {REGIONS_N_BINS})')
    p_rg.add_argument('--bin-scale', default='lin', choices=('lin', 'log'),
                      help="bins uniformes ('lin', padrão) ou log (d_max/1e3 a d_max)")
    p_rg.add_argument('--ang-canto', type=float, default=30.0, help='graus (default: 30)')
    p_rg.add_argument('--subset', **SUBSET_ARG)
    p_rg.add_argument('--out', type=Path, default=OUT_ROOT / 'dados', help='diretório de saída')
    p_tq = sp.add_parser('torque', help='torque FEMM x gabarito x modelos (theta-e/batch/scatter)')
    p_tq.add_argument('mode', choices=('theta-e', 'batch', 'scatter'))
    p_tq.add_argument('--idx', type=int, nargs='+', default=None,
                      help='theta-e: índices das amostras no raw (default: 5 amostras do conjunto de '
                           'TESTE do split.json da run de referência, 1 por faixa de 2 A de corrente, '
                           'seed 0 -- select_batch_samples)')
    p_tq.add_argument('--loss', default='mae', choices=('mse', 'mae'))
    p_tq.add_argument('--archs', nargs='+', default=None, help='default: todas (bateria bldc + FNO_SplitGNN)')
    p_tq.add_argument('--femm', action='store_true', help='resolve as varreduras no FEMM antes')
    p_tq.add_argument('--cache-only', action='store_true',
                      help='batch: não chama o FEMM; ângulos sem cache válido são pulados e registrados')
    p_tq.add_argument('--workers', type=int, default=None, help='processos de parse (default: TORQUE_WORKERS)')
    p_tq.add_argument('--first', type=int, default=None,
                      help='batch: só as K primeiras amostras da seleção (placeholder)')
    p_tq.add_argument('--n-theta', type=int, default=None, help='default: 24 (theta-e) / 16 (batch)')
    p_tq.add_argument('--n-samples', type=int, default=80, help='batch: nº de amostras')
    p_tq.add_argument('--n-per-chunk', type=int, default=8, help='scatter: amostras por chunk do subset')
    p_tq.add_argument('--subset', **SUBSET_ARG)
    p_tq.add_argument('--limit', type=int, default=None, help='smoke: ângulos/amostras limitados')
    p_tq.add_argument('--out', type=Path, default=OUT_ROOT / 'dados' / 'torque')
    p_tq.add_argument('--raw-dir', type=Path, default=RAW_DIR,
                      help=f'raw (valid_designs.csv + .ans) (default: {RAW_DIR})')
    p_tq.add_argument('--work-dir', type=Path, default=TORQUE_TMP,
                      help=f'soluções FEMM das varreduras e temporários (default: {TORQUE_TMP})')
    p_sat = sp.add_parser('saturation', help='saturação do aço x curva B-H (só gabarito)')
    p_sat.add_argument('n', nargs='?', type=int, default=None, help='nº de amostras (default: todas)')
    p_sat.add_argument('--knee-frac', type=float, nargs='+', default=[0.5],
                       help='joelho: mu_eff = frac*máx (default 0.5; vários -> vários contornos)')
    p_sat.add_argument('--check-femm', action='store_true',
                       help='confere mu_eff x mo_getpointvalues do FEMM na 1ª amostra (Windows)')
    p_sat.add_argument('--subset', **SUBSET_ARG)
    p_sat.add_argument('--out', type=Path, default=OUT_ROOT / 'dados')
    p_tm = sp.add_parser(
        'timing', formatter_class=argparse.RawDescriptionHelpFormatter,
        help='custo: t_FEMM (fkn.exe) x t_pre + t_inf, mesma malha; dados da tab:cost',
        description=(
            'Custo computacional com a MESMA malha nos dois lados; a geração da malha não entra '
            'em nenhum tempo. Medianas entre amostras (IQR entre amostras).\n'
            '  t_FEMM: só o solver = duração do fkn.exe disparado pelo mi_analyze (polling dos '
            f'filhos do femm.exe a {POLL_S * 1e3:.0f} ms; o intervalo real vai no JSON); inclui a '
            'leitura da malha e a escrita do .ans pelo solver. O mi_analyze REMALHA (triangle.exe '
            '2x, ver "remesh"), então não é o t_FEMM. Fora: abrir/fechar o FEMM, geometria, '
            'mi_createmesh, triangle.exe, ler o .ans.\n'
            '  t_pre: .ans -> entrada codificada na GPU, mesmas funções dos parsers (conferido '
            'igual): read_mesh (sem a coluna A; os bytes de A estão nas mesmas linhas), '
            'materiais, x_hw (malha -> grade), grafos, encode (CPU -> GPU + z-score). Fora: '
            'malha e read_solution (A, gravada à parte). 1 aquecimento + 5 rep./amostra.\n'
            '  t_inf: best.pth, inference_mode, lote 1, forward + desnormalização (+ grade -> nós '
            'no FNO2d; parcelas à parte), cuda.synchronize antes/depois. 3 aquecimentos no '
            'início + 10 rep./amostra.\n'
            'Afinidade (--cpu-affinity pcores): Python e femm.exe (triangle/fkn herdam) só nos '
            'núcleos P de CPUs híbridas, nos dois lados.\n'
            'Modos: remesh (o mi_analyze remalha?), femm (t_FEMM + t_pre), infer (t_inf + '
            'varredura de lote), table (nada a medir; a tabela sai do make_tables), all (remesh + femm + infer).\n'
            'Saída: dados/timing.json (tab:cost: python -m scripts.make_tables --tab cost). Windows com FEMM e GPU.'))
    p_tm.add_argument('what', nargs='?', default='all',
                      choices=('remesh', 'femm', 'infer', 'table', 'all'))
    p_tm.add_argument('--n-samples', '--n-femm', dest='n_samples', type=int, default=50,
                      help='amostras igualmente espaçadas do subset (as mesmas nos 3 tempos)')
    p_tm.add_argument('--warmup', type=int, default=3, help='aquecimentos da inferência (no início)')
    p_tm.add_argument('--reps', type=int, default=10, help='repetições da inferência por amostra')
    p_tm.add_argument('--pre-warmup', type=int, default=1, help='aquecimentos do t_pre por amostra')
    p_tm.add_argument('--pre-reps', type=int, default=5, help='repetições do t_pre por amostra')
    p_tm.add_argument('--no-sweep', action='store_true', help='sem a varredura de lote')
    p_tm.add_argument('--sweep-warmup', type=int, default=10)
    p_tm.add_argument('--sweep-reps', type=int, default=100)
    p_tm.add_argument('--max-batch', type=int, default=512, help='maior lote tentado (potências de 2)')
    p_tm.add_argument('--loss', default='mae', choices=('mse', 'mae'))
    p_tm.add_argument('--archs', nargs='+', default=list(TIMING_ARCHS))
    p_tm.add_argument('--remesh-reps', type=int, default=3)
    p_tm.add_argument('--cpu-affinity', default='pcores', choices=('pcores', 'none'),
                      help='pcores: Python e femm.exe só nos núcleos P (CPU híbrida)')
    p_tm.add_argument('--gpu-spinup-s', type=float, default=2.0,
                      help='GPU ocupada (matmul, sem o modelo) antes dos aquecimentos de cada run')
    p_tm.add_argument('--subset', **SUBSET_ARG)
    p_tm.add_argument('--out', type=Path, default=OUT_ROOT / 'dados')
    p_tt = sp.add_parser('train-table', help='tabela de treinamento a partir dos logs das runs')
    p_tt.add_argument('--out', type=Path, default=OUT_ROOT / 'dados', help='diretório de saída')
    a = ap.parse_args()
    if a.cmd == 'eval':
        run_eval(a.out, a.n, a.subset)
    elif a.cmd == 'surface':
        if a.pct is not None and a.idx in ('mse', 'mae'):
            a.idx, a.loss = None, a.idx
        if a.pct is None and a.idx is None:
            ap.error('surface: informe IDX ou --pct P')
        run_surface(None if a.idx is None else int(a.idx), a.loss or 'mae', a.data,
                    pct=a.pct, eval_dir=a.eval_data, ref_run=a.ref_run, vmax=a.vmax)
    elif a.cmd == 'regions':
        run_regions(a.out, a.n, a.d, a.d_max, a.n_bins, a.bin_scale, a.ang_canto, a.subset)
    elif a.cmd == 'torque':
        run_torque(a.mode, a.out, a.loss, a.archs, a.femm, a.idx, a.n_theta,
                   a.n_samples, a.n_per_chunk, a.limit, a.raw_dir, a.work_dir, a.subset,
                   a.first, a.cache_only, a.workers)
    elif a.cmd == 'saturation':
        run_saturation(a.out, a.n, tuple(a.knee_frac), a.check_femm, a.subset)
    elif a.cmd == 'timing':
        run_timing(a.what, a.out, a.n_samples, a.warmup, a.reps, a.pre_warmup, a.pre_reps,
                   not a.no_sweep, a.sweep_warmup, a.sweep_reps, a.max_batch, a.subset, a.loss,
                   tuple(a.archs), a.remesh_reps, a.cpu_affinity, a.gpu_spinup_s)
    elif a.cmd == 'train-table':
        run_train_table(a.out)
