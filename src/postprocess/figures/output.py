"""
Gravação das figuras do artigo: PDF vetorial + PNG a config.DPI, mesmo nome, na pasta de saída.
"""
from pathlib import Path

from src.postprocess.figures.config import DPI

PAD_IN = 0.02                                  # margem do bbox 'tight' [in] (padrão do mpl: 0,1)


def tight_width(fig):
    """Largura [in] da página que o bbox_inches='tight' (com PAD_IN) grava: medida num PDF em
    memória (o get_tightbbox antes do savefig não bate com o recorte do savefig)."""
    import io
    import re
    buf = io.BytesIO()
    fig.savefig(buf, format='pdf', bbox_inches='tight', pad_inches=PAD_IN)
    box = re.search(rb'/MediaBox \[\s*([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)', buf.getvalue())
    return (float(box.group(3)) - float(box.group(1))) / 72


def fit_width(make, width, tol=0.003, n_iter=4):
    """make(w) -> (fig, meta) desenhado com largura w [in]; refaz a figura até a página gravada
    com tight (rótulos que passam da borda incluídos) ter largura `width` (fontes fixas em pt:
    o excesso é quase constante, converge em 1-2 passos). meta['fit'] registra w e a largura."""
    import matplotlib.pyplot as plt
    w = width
    for _ in range(n_iter):
        fig, meta = make(w)
        tw = tight_width(fig)
        if abs(tw - width) <= tol:
            break
        plt.close(fig)
        w -= tw - width
    meta['fit'] = dict(target_width_in=width, page_width_in=tw, draw_width_in=w)
    return fig, meta


def save(fig, name, out_dir: Path, tight=False, meta=None, fig_id=None, lang=None):
    """<out_dir>/<name>.pdf e .png (+ <name>.json de proveniência); fecha a figura. tight:
    bbox_inches='tight' com PAD_IN (F3/F4, cuja colorbar passa da borda) -- sem ele a página
    é exatamente o figsize. Commit nos metadados do PDF e do PNG. -> [pdf, png, json]."""
    import matplotlib.pyplot as plt
    from src.postprocess.figures import provenance as P
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    g = P.git_info(out_dir)
    kw = dict(bbox_inches='tight', pad_inches=PAD_IN) if tight else {}
    pdf, png = out_dir / f'{name}.pdf', out_dir / f'{name}.png'
    fig.savefig(pdf, metadata=P.pdf_metadata(name, g), **kw)
    fig.savefig(png, dpi=DPI, metadata=P.png_metadata(name, g), **kw)
    plt.close(fig)
    rec = P.write_record(out_dir, name, fig_id or name, meta or {}, g, [pdf, png], lang)
    return [pdf, png, rec]
