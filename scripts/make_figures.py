"""
Gera as figuras do artigo (src/postprocess/figures/) em PDF vetorial + PNG 300 dpi.

    python -m scripts.make_figures --fig F4            # uma figura (F2 = as 4 arquiteturas)
    python -m scripts.make_figures --fig F2 F5
    python -m scripts.make_figures --all
    python -m scripts.make_figures --all --lang en --out <pasta>

Padrão: saída em docs/figures/ com os nomes do Images/ do Overleaf, idioma pt. Ao lado de
cada figura, <nome>.json com a proveniência (commit, alterações não commitadas, data, amostra e
critério, runs/checkpoints, entradas com sha256, parâmetros); o commit vai também nos
metadados do PDF (Subject/Keywords) e do PNG ('Commit').
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                  # também como `python scripts/make_figures.py`
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)                                 # caminhos relativos do pós-processamento (data/logs)


def main():
    from src.postprocess.figures import registry
    from src.postprocess.figures.config import FIG_DIR
    from src.postprocess.figures.strings import LANGS, set_lang
    reg = registry()
    groups = sorted({k.split('_')[0] for k in reg})
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--fig', nargs='+', choices=groups)
    g.add_argument('--all', action='store_true')
    ap.add_argument('--lang', choices=LANGS, default='pt')
    ap.add_argument('--out', type=Path, default=FIG_DIR)
    a = ap.parse_args()
    set_lang(a.lang)
    want = groups if a.all else a.fig
    keys = [k for k in reg if k.split('_')[0] in want]

    import matplotlib.pyplot as plt
    from src.postprocess.figures.output import save
    from src.postprocess.plots.primitives import apply_article_style, apply_style
    for k in keys:
        spec = reg[k]
        with plt.rc_context():
            apply_style()
            apply_article_style(spec['font'])
            fig, meta = spec['make']()
            paths = save(fig, spec['name'], a.out, tight=spec['tight'], meta=meta, fig_id=k,
                         lang=a.lang)
        print(f'{k}: ' + ', '.join(str(p) for p in paths))


if __name__ == '__main__':
    main()
