"""tab:torque-fluxo: torque de EXCITAÇÃO pelo fluxo concatenado (arco único, flux_linkage_arc.flux_torque_arc)
sobre o B PREDITO × torque de Arkkio sobre o campo de referência (smooth), nas MESMAS 608 amostras de teste
e com os MESMOS checkpoints (best.pth) da tab:torque (dados/torque/scatter_all/scatter_{loss}.json,
`postprocess torque scatter --n-per-chunk 32 --out resultados/BLDC_138x276/dados/torque/scatter_all`).

B predito por elemento = torque.pred_elem_xy, a mesma regra que alimenta o Arkkio da tab:torque:
  FNO2d, FNO_GNN       : valores nodais (campo suavizado) -> média dos 3 vértices;
  FNO_BipartiteGNN: B por elemento (degrau) -- é a "FNO_Bipartite" da tabela;
  FNO_SplitGNN         : N_base, média das 3 cópias do material do elemento.
Sem reconstrução de A. Corrente = a do design (current_amplitude, current_angle do CSV).
Referência por amostra = Arkkio do smooth, recalculado e conferido contra T_smooth do scatter (e o rms
1030,1 mN·m). Piso do método (fora da tabela): fluxo concatenado sobre o smooth × Arkkio do smooth.

    python -m scripts.torque_flux_arc [--workers 6] [--summary-only]
Cache por amostra (retomável): data/temp/flux_table/sample_XXXXXX.json
Saída: resultados/BLDC_138x276/dados/torque/scatter_all/flux_arc_table.json (bruto por amostra + resumo).
A tabela LaTeX sai de `python -m scripts.make_tables --tab torque_fluxo`.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.postprocess import OUT_ROOT, _torque_runs
from src.postprocess.samples import RAW_DIR
from src.postprocess.torque import read_rows

SC = OUT_ROOT / 'dados' / 'torque' / 'scatter_all'
CACHE = Path('data/temp/flux_table')
ARCHS = ('FNO2d', 'FNO_GNN', 'FNO_BipartiteGNN', 'FNO_SplitGNN')
LOSSES = ('mse', 'mae')
T_REF_RMS_TAB = 1030.1      # mN·m, tab:torque


def _parse(i, row):
    from src.data_gen.parsers.ans_parsing import read_ans
    from src.postprocess.torque import parse_torque_sample
    p = RAW_DIR / f'sample_{i:06d}.ans.gz'
    ans = read_ans(p)
    return parse_torque_sample(p, row, True), ans.lines, ans.nodes[:, :2].astype(np.float64), ans.elems


def compute(ids, rows, runs, workers, cache=CACHE):
    """Calcula (e grava no cache) as amostras de `ids` que ainda não estão no cache."""
    from src.data_gen.motor_constants import phase_currents
    from src.postprocess.flux_linkage_arc import PointField, flux_torque_arc, slot_geometry
    from src.postprocess.inference import to_torch_sample
    from src.postprocess.torque import band_torque, gap, pred_elem_xy, stack_length_m
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not (cache / f'sample_{i:06d}.json').exists()]
    print(f'{len(ids) - len(todo)} em cache, {len(todo)} a calcular', flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for b in range(0, len(todo), 32):
            batch = todo[b:b + 32]
            futs = [ex.submit(_parse, i, rows[i]) for i in batch]
            for i, f in zip(batch, futs):
                lay, lines, xy, el = f.result(); row = rows[i]; tq = lay['torque']
                r1, r2 = gap(row); dep = stack_length_m(row); G = slot_geometry(row)
                i_ph = phase_currents(float(row['current_amplitude [A]']), float(row['current_angle [deg]']))
                F = PointField(xy, el[:, :3]); ts = to_torch_sample(lay)
                fl = lambda B: float(flux_torque_arc(lines, xy, el, B, dep, i_ph, G, F)[0])
                rec = dict(idx=i, I=float(row['current_amplitude [A]']),
                           T_arkkio_ref=float(band_torque(tq['smooth'], tq['cen'], tq['area'], tq['mat'], r1, r2, dep)[0]),
                           T_flux_ref=fl(tq['smooth']))
                for loss, rr in runs.items():
                    for r in rr.values():
                        rec[f"T_flux_pred_{r['arch']}_{loss}"] = fl(pred_elem_xy(r['arch'], r, lay, ts))
                out = cache / f'sample_{i:06d}.json'
                out.with_suffix('.tmp').write_text(json.dumps(rec)); os.replace(out.with_suffix('.tmp'), out)
            print(f'  {min(b + 32, len(todo))}/{len(todo)}', flush=True)


def article_runs(sc):
    """Runs do artigo por perda, conferidas contra as do scatter (mesmos checkpoints da tab:torque)."""
    runs = {}
    for l in LOSSES:
        runs[l] = _torque_runs(l, list(ARCHS))
        for r in runs[l].values():
            m = sc[l]['runs'][r['arch']]
            assert Path(m['run_dir']) == Path(r['run_dir']) and int(m['best_epoch']) == int(r['epoch']), \
                f"{l} {r['arch']}: run/época diferente da tab:torque ({m} × {r['run_dir']}, {r['epoch']})"
        print(l, {r['arch']: (r['run_dir'], r['epoch']) for r in runs[l].values()}, flush=True)
    return runs


def summarize(sc, ids, cache=CACHE):
    """Resumo por arch × perda (média e P95 de |T_fluxo − T_Arkkio,ref|, em mN·m e % do rms da referência)."""
    R = [json.loads((Path(cache) / f'sample_{i:06d}.json').read_text()) for i in ids]
    ref = np.array([r['T_arkkio_ref'] for r in R]) * 1e3
    saved = np.array(sc['mse']['T_smooth']) * 1e3                    # referência: recalculada × tab:torque
    d_max = float(np.abs(ref - saved).max())
    rms = float(np.sqrt(np.mean(ref ** 2)))
    print(f'T_ref_rms recalculado = {rms:.3f} mN·m (tab:torque {T_REF_RMS_TAB}; scatter {sc["mse"]["stats"]["pred_FNO2d"]["rms_ref_mNm"]:.3f}); '
          f'máx |T_ref recalc − T_smooth gravado| = {d_max:.2e} mN·m')
    if abs(rms - T_REF_RMS_TAB) > 0.05 or d_max > 1e-3:
        raise SystemExit('T_ref_rms NÃO bate com a tab:torque -- parar e avisar.')
    stat = lambda e: dict(mean_mNm=float(e.mean()), p95_mNm=float(np.percentile(e, 95)),
                          mean_pct=float(100 * e.mean() / rms), p95_pct=float(100 * np.percentile(e, 95) / rms))
    floor = stat(np.abs(np.array([r['T_flux_ref'] for r in R]) * 1e3 - ref))
    table = {}
    for arch in ARCHS:
        for l in LOSSES:
            e = np.abs(np.array([r[f'T_flux_pred_{arch}_{l}'] for r in R]) * 1e3 - ref)
            s = stat(e)
            ea = np.abs(np.array(sc[l][f'T_pred_{arch}']) * 1e3 - saved)     # Arkkio da tab:torque
            s['arkkio'] = stat(ea)
            table[f'{arch}_{l}'] = s
    return dict(desc=__doc__, n=len(ids), T_ref_rms_mNm=rms, max_diff_ref_vs_tab_mNm=d_max,
                runs={l: sc[l]['runs'] for l in LOSSES}, table=table, floor_flux_on_ref=floor, samples=R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--summary-only', action='store_true', help='só refaz o resumo a partir do cache')
    a = ap.parse_args()
    sc = {l: json.loads((SC / f'scatter_{l}.json').read_text(encoding='utf-8')) for l in LOSSES}
    ids = sc['mse']['idx']
    assert ids == sc['mae']['idx'], 'amostras diferentes entre mse e mae'
    if not a.summary_only:
        compute(ids, read_rows(RAW_DIR), article_runs(sc), a.workers)
    out = summarize(sc, ids)
    (SC / 'flux_arc_table.json').write_text(json.dumps(out, indent=1))
    floor = out['floor_flux_on_ref']
    print(f"piso (fluxo sobre a referência × Arkkio da referência): média {floor['mean_mNm']:.1f} mN·m "
          f"({floor['mean_pct']:.1f}%), P95 {floor['p95_mNm']:.1f} mN·m ({floor['p95_pct']:.1f}%)")
    print(f"\n{'linha':<28}{'Arkkio média%':>14}{'fluxo média%':>14}{'Arkkio P95%':>13}{'fluxo P95%':>12}")
    for k, s in out['table'].items():
        print(f"{k:<28}{s['arkkio']['mean_pct']:>14.1f}{s['mean_pct']:>14.1f}{s['arkkio']['p95_pct']:>13.1f}{s['p95_pct']:>12.1f}")
    print(f"-> {SC / 'flux_arc_table.json'}")


if __name__ == '__main__':
    main()
