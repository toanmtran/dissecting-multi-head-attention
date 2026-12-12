"""Build the report using a real LaTeX engine, then render every page for QA."""
from __future__ import annotations
import argparse
import shutil
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--render',action='store_true')
    a=p.parse_args()
    report=ROOT/'report'
    build=ROOT/'tmp/latex'
    build.mkdir(parents=True,exist_ok=True)
    engine=shutil.which('xelatex')
    if not engine: raise RuntimeError('Install TeX Live or MiKTeX (xelatex and bibtex).')
    extra=['--disable-installer'] if 'miktex' in engine.lower() else []
    commands=[
        [engine,*extra,'-interaction=nonstopmode','-halt-on-error',f'-output-directory={build}','report.tex'],
        [shutil.which('bibtex'),str(build/'report')],
        [engine,*extra,'-interaction=nonstopmode','-halt-on-error',f'-output-directory={build}','report.tex'],
        [engine,*extra,'-interaction=nonstopmode','-halt-on-error',f'-output-directory={build}','report.tex'],
    ]
    for i,cmd in enumerate(commands):
        result=subprocess.run(cmd,cwd=report,capture_output=True,text=True,errors='replace')
        (build/f'command-{i+1}.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
        if result.returncode:
            print(result.stdout[-10000:]);print(result.stderr[-3000:])
            raise RuntimeError(f'LaTeX build failed, see {build}')
        if i == 1:
            # MiKTeX searches the source directory before the output directory.
            shutil.copy2(build / 'report.bbl', report / 'report.bbl')
    final=ROOT/'output/pdf/capstone_report.pdf'
    final.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(build/'report.pdf',final)
    shutil.copy2(build/'report.bbl',report/'report.bbl')
    print(f'Built {final}')
    if a.render:
        import fitz
        out=ROOT/'tmp/pdfs/report'
        out.mkdir(parents=True,exist_ok=True)
        assert out.resolve().is_relative_to(ROOT.resolve())
        for old in out.glob('page-*.png'):old.unlink()
        d=fitz.open(final)
        poppler=shutil.which('pdftoppm')
        if poppler:
            subprocess.run([poppler,'-r','115','-png',str(final),str(out/'page')],check=True)
        else:
            for i,page in enumerate(d):
                page.get_pixmap(matrix=fitz.Matrix(1.6,1.6)).save(out/f'page-{i+1:02d}.png')
        print(f'Rendered {len(d)} pages to {out}')


if __name__=='__main__': main()
