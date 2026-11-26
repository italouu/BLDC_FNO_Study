"""
Proveniência das figuras do artigo (as figuras ficam fora do git; o código, dentro):
  - <nome>.json ao lado do PDF/PNG: commit (e se havia alterações não commitadas nos arquivos
    versionados), data, idioma, amostra e critério, runs/checkpoints, arquivos de entrada (com
    sha256), parâmetros, versões e o comando;
  - commit gravado também nos metadados do PDF (Subject/Keywords) e do PNG (texto 'Commit').
"""
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from src.postprocess.figures.config import ROOT


def _git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def git_info(out_dir=None):
    """{'commit', 'dirty', 'dirty_files'}: dirty = arquivos versionados alterados e não
    commitados (os não versionados não contam), fora de out_dir (as próprias figuras que
    estão sendo gravadas não contam)."""
    raw = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    changed = [l[3:] for l in raw.splitlines() if l.strip()]
    if out_dir is not None:
        o = _rel(Path(out_dir).resolve()).rstrip('/') + '/'
        changed = [c for c in changed if not c.startswith(o)]
    return dict(commit=_git('rev-parse', 'HEAD'), dirty=bool(changed), dirty_files=changed)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _rel(p):
    p = Path(p)
    try:
        return (p if not p.is_absolute() else p.relative_to(ROOT)).as_posix()
    except ValueError:
        return p.as_posix()


def file_record(path):
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    return dict(path=_rel(p), bytes=p.stat().st_size, sha256=sha256(p))


def commit_tag(g):
    return g['commit'] + (' (com alterações não commitadas)' if g['dirty'] else '')


def pdf_metadata(name, g):
    return {'Title': name, 'Subject': f'commit {commit_tag(g)}',
            'Keywords': f'commit={g["commit"]}; dirty={g["dirty"]}',
            'Creator': 'src.postprocess.figures (scripts/make_figures.py)'}


def png_metadata(name, g):
    return {'Title': name, 'Commit': commit_tag(g),
            'Software': 'src.postprocess.figures (scripts/make_figures.py)'}


def write_record(out_dir, name, fig_id, meta, g, files, lang):
    """<out_dir>/<name>.json -> caminho."""
    import matplotlib
    rec = dict(
        figure=fig_id, name=name, lang=lang,
        commit=g['commit'], dirty=g['dirty'], dirty_files=g['dirty_files'],
        date=datetime.now().astimezone().isoformat(timespec='seconds'),
        sample=meta.get('sample'), sample_rule=meta.get('sample_rule'), loss=meta.get('loss'),
        runs=meta.get('runs'),
        inputs=[file_record(p) for p in meta.get('inputs', [])],
        params=meta.get('params'), fit=meta.get('fit'),
        outputs=[file_record(p) for p in files],
        versions=dict(python=platform.python_version(), matplotlib=matplotlib.__version__,
                      numpy=__import__('numpy').__version__),
        command=' '.join([Path(sys.argv[0]).name, *sys.argv[1:]]),
    )
    path = Path(out_dir) / f'{name}.json'
    path.write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    return path
