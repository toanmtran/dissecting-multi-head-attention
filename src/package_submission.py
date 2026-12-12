"""Create a compact, explicit-allowlist course submission archive."""
from __future__ import annotations
import ast
import hashlib
import json
import re
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def course_scripts():
    folder=ROOT/'src'
    modules={p.stem:p for p in folder.glob('*.py')}
    entries="""prepare_run fetch_resources prepare_data verify_core trace_gate run_experiments margin_extension
        collect_attention probe_interventions benchmark_pruning analyze_results compare_score_scaling
        generate_report_data joint_numbers team_evidence make_report_figures attention_atlas
        prepare_slide_data slide_pdf build_report check_results audit_submission package_submission""".split()
    pending=[modules[name] for name in entries]
    paths=set()
    while pending:
        path=pending.pop()
        if path in paths:
            continue
        paths.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node,ast.ImportFrom) and node.module in modules:
                pending.append(modules[node.module])
            elif isinstance(node,ast.Import):
                pending.extend(modules[n.name] for n in node.names if n.name in modules)
    return paths

def report_inputs():
    """Follow the LaTeX inputs so the course archive contains the artwork readers see."""
    directory=ROOT/'report'
    files={directory/'references.bib',directory/'report.bbl'}
    figures=set()
    pending=[directory/'report.tex']
    while pending:
        source=pending.pop()
        if source in files:
            continue
        files.add(source)
        tex=source.read_text(encoding='utf-8')
        pending.extend(directory/(name+'.tex') for name in re.findall(r'\\input\{([^}]+)\}',tex))
        figures.update(directory/'figures'/name for name in re.findall(r'\\widefigure\{(study_[^}]+\.pdf)\}',tex))
    files.update((directory/'fonts').glob('*'))
    return files|figures,figures


def main():
    audit=json.loads((ROOT/'results/submission_audit.json').read_text())
    assert audit['all_passed']
    files=[ROOT/p for p in ['README.md','REPRODUCING.md','SUBMISSION_CHECKLIST.md','requirements.txt',
        'results/README.md',
        'research/protocol.json','research/protocol_amendment.json','research/integration_protocol.json',
        'research/sources.json','research/analysis_notes.json',
        'data/input_manifest.json','data/splits.json','data/data_summary.json',
        'data/sst2/validation.parquet','data/model/README.md',
        'team_study/README.md','team_study/provenance.json',
        'report/generated/numbers.tex','report/generated/joint_numbers.tex','report/figures/A1_all_attention_heads.pdf']]
    latex_files,figures=report_inputs()
    files.extend(latex_files)
    files.extend(course_scripts())
    for figure in figures:
        files.extend(figure.with_suffix(ext) for ext in ('.svg','.png'))
    team=json.loads((ROOT/'team_study/provenance.json').read_text())
    files.extend(ROOT/'team_study'/name for name in team['files'])
    for folder,patterns in [('src/fonts',['*.ttf','OFL.txt']),
        ('results',['*.json','*.csv','run.log']),('results/predictions',['*.npz']),
        ('results/integration',['*.json']),('results/integration/predictions',['*.npz']),
        ('results/scores',['*.npz']),('slides',['*.mjs','*.json','*.md']),
        ('output/pdf',['capstone_report.pdf','capstone_slides.pdf'])]:
        for pattern in patterns:files.extend((ROOT/folder).glob(pattern))
    files.extend((ROOT/'results').glob('*.npz'))
    files=sorted(set(p for p in files if p.name not in {'masks_in_progress.json','visual_review.json'}))
    for p in files:
        assert p.is_file(),p
        rel=p.relative_to(ROOT)
        assert not any(word in str(rel).lower() for word in ['kaggle-accounts','token_secret','password'])
        assert p.suffix not in ['.bin','.safetensors']
    manifest={}
    for p in files:
        with p.open('rb') as handle:h=hashlib.file_digest(handle,'sha256').hexdigest()
        manifest[p.relative_to(ROOT).as_posix()]={'bytes':p.stat().st_size,'sha256':h}
    for name,meta in audit['pdfs'].items():
        if manifest[f'output/pdf/{name}.pdf']['sha256'] != meta['sha256']:
            raise RuntimeError(f'{name} changed. Rebuild the report and run src/audit_submission.py --record.')
    dest=ROOT/'output/capstone_submission.zip'
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in files:z.write(p,p.relative_to(ROOT).as_posix())
        z.writestr('SUBMISSION_MANIFEST.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(manifest)|{'SUBMISSION_MANIFEST.json'}
        for name,info in manifest.items():
            assert hashlib.sha256(z.read(name)).hexdigest()==info['sha256'],name
    source_zip=ROOT/'output/capstone_report_source.zip'
    with zipfile.ZipFile(source_zip,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(latex_files):
            z.write(p,p.relative_to(ROOT/'report').as_posix())
    with zipfile.ZipFile(source_zip) as z:
        assert z.testzip() is None and 'report.tex' in z.namelist()
        assert len([f for f in z.namelist() if f.endswith('.pdf')])==len(figures)==9
    print(f'Packaged {len(files)} files; {dest.stat().st_size/2**20:.2f} MiB: {dest}')


if __name__=='__main__':main()
