"""
Entradas já salvas das figuras (nada de inferência nem de recálculo de métricas):
  - runs do artigo (mesma regra do regions: bateria bldc + FNO_SplitGNN, best.pth de cada),
    só os diretórios, sem carregar os modelos;
  - predições salvas dos chunks (chunk_inference.load_prediction) levadas aos pontos de
    avaliação das métricas com as funções do surface/regions (_surface_points, _split_points);
  - mapas por triângulo do surface (dados/surface_error/sample_XXXXXX_<loss>.{npz,json}).
"""
import json
from pathlib import Path

import numpy as np

from src.postprocess.figures.config import ARCHS, DADOS, ROOT


def article_runs(loss, sample_idx):
    """{'<arch>_<loss>': dict(arch, loss, run, run_dir, epoch, ckpt, pred)} das 4 archs do artigo:
    mesmos run_dir de scripts.postprocess._regions_runs (find_runs + find_split_runs). epoch vem
    do .npz da predição salva (meta_epoch); ckpt = tag do best.pth (tamanho_mtime_ns) que
    identifica a predição salva."""
    from scripts.postprocess import ROOT_S
    from src.postprocess.chunk_inference import pred_dir
    from src.postprocess.inference import find_runs, find_split_runs
    dirs = {a: d for (a, l), d in find_runs(ROOT_S).items() if l == loss}
    dirs['FNO_SplitGNN'] = find_split_runs(ROOT_S)[loss]
    out = {}
    for a in ARCHS:
        d = dirs[a]
        p = pred_dir(d) / f'sample_{sample_idx:06d}.npz'
        if not p.exists():
            raise FileNotFoundError(f'predição salva ausente: {p} (rodar scripts.infer_chunks; '
                                    f'as figuras não fazem inferência)')
        with np.load(p) as z:
            epoch = int(z['meta_epoch'])
        out[f'{a}_{loss}'] = dict(arch=a, loss=loss, run=d.name, run_dir=str(d), epoch=epoch,
                                  ckpt=p.parent.parent.name,
                                  pred=str(p.relative_to(ROOT)) if p.is_absolute() else str(p))
    return out


def saved_points(sample_idx):
    """points(arch, run, lay) para zoom_geom.compute_errors: a predição salva da amostra
    nos pontos de avaliação -- (|B|_mod, |B|_FEMM, peso, triângulo, conjunto), igual ao
    caminho com predict/predict_split (mesmas funções de superfície)."""
    import torch
    from scripts.postprocess import _split_points, _surface_points
    from src.postprocess.chunk_inference import load_prediction

    def points(arch, run, lay):
        p = load_prediction(Path(run['run_dir']), sample_idx)
        if p is None:
            raise FileNotFoundError(f"predição salva ausente: {run['run_dir']} #{sample_idx}")
        if arch == 'FNO_SplitGNN':
            mm, mf, w, ps = _split_points(lay, p['y_base'].astype(np.float64))
            M, K = lay['mesh_quad']['mag'].shape
            return mm, mf, w, np.repeat(np.arange(M), K), ps
        yn = torch.from_numpy(p['y']) if 'y' in p else None
        return _surface_points(arch, lay, torch.from_numpy(p['out_hw']), yn, with_set=True)
    return points


def surface_maps(sample_idx, loss):
    """(npz, json, caminhos) do surface da amostra: e_tri_<arch>, b_tri_ref, in_omega, xy,
    elems, iface_edges; json com vmax_T, p99_T, runs."""
    stem = DADOS / 'surface_error' / f'sample_{sample_idx:06d}_{loss}'
    pz, pj = stem.with_suffix('.npz'), stem.with_suffix('.json')
    with np.load(pz) as z:
        Z = {k: z[k] for k in z.files}
    J = json.loads(pj.read_text(encoding='utf-8'))
    return Z, J, [pz, pj]
