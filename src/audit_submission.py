"""Check scientific records and compiled artifacts before packaging."""
from __future__ import annotations

import argparse
import hashlib
import json
import py_compile
import re
from pathlib import Path

import numpy as np
import pandas as pd
import fitz
from pypdf import PdfReader
from scipy.special import logsumexp
from uncertainty import paired_ci

ROOT=Path(__file__).resolve().parents[1]


def load(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
def digest(path):
    with path.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()

def audit_gate_sweep():
    trace=load('results/gate_trace.json')
    with np.load(ROOT/'results/scores/calibration_13.npz') as saved:
        g=saved['gradient']
        i,l,h=np.unravel_index(np.abs(g).argmax(),g.shape)
        assert (trace['layer'],trace['head'],trace['training_id'])==(l+1,h+1,saved['ids'][i])
        np.testing.assert_allclose(trace['gate'],np.linspace(0.,1.,41),atol=1e-9)
        np.testing.assert_allclose(trace['slope_at_one'],g[i,l,h],atol=2e-5)
        np.testing.assert_allclose(trace['loss'][-1],saved['losses'][i],atol=2e-5)
    loss=np.array(trace['loss'])
    assert len(loss)==41 and np.isfinite(loss).all()
    assert round(float(loss[0]-loss[-1]),3)==-.817
    assert round(-trace['slope_at_one'],3)==-.812
    return {'observations':len(loss),'predicted_change':-trace['slope_at_one'],
            'measured_change':float(loss[0]-loss[-1])}


def audit_report_art():
    tex='\n'.join(p.read_text(encoding='utf8') for p in (ROOT/'report').glob('*.tex'))
    art=re.findall(r'\\widefigure\{(study_[a-z_]+\.pdf)\}',tex)
    assert len(set(art))==len(art)==9
    for name in art:
        with fitz.open(ROOT/'report/figures'/name) as doc:
            pg=doc[0]
            assert not pg.get_images() and len(pg.get_drawings())>60,name
            for ref,_,kind,*_ in pg.get_fonts():
                assert kind!='Type3' and doc.extract_font(ref)[-1],(name,ref)
            for b in pg.get_text('dict')['blocks']:
                for line in b.get('lines',[]):
                    for run in line['spans']:
                        assert pg.rect.contains(fitz.Rect(run['bbox'])),(name,run['text'])
    return len(art)


def audit_pictured_heads():
    probe=load('results/probe_interventions.json')
    illustration=load('results/illustration_attention.json')
    assert probe['sentence']==illustration['text']
    assert illustration['layers_in_detail']==[6,12]
    assert illustration['head_selection']==probe['selection']
    with np.load(ROOT/'results/scores/calibration_13.npz') as ranking:
        positions=[[layer+1,int(ranking['raw'][layer].argmax())+1] for layer in (5,11)]
    cases=probe['cases']
    assert [v['removed'] for v in cases]==[None,*positions]
    with np.load(ROOT/'results/illustration_attention.npz') as reference:
        np.testing.assert_allclose(cases[0]['logits'],reference['logits'][0],atol=2e-5,rtol=0)
    for row in cases:
        logits=np.asarray(row['logits'])
        np.testing.assert_allclose(row['margin'],logits[1]-logits[0],atol=1e-6,rtol=0)
        np.testing.assert_allclose(row['positive_probability'],np.exp(logits[1]-logsumexp(logits)),atol=2e-7,rtol=0)
        assert logits.argmax()==1
    return [v['margin'] for v in cases]

def audit_follow_up(ids, labels):
    summary=load('results/integration/bert_score_scaling.json')
    assert summary['n']==len(ids) and summary['budget']==72
    assert [r['seed'] for r in summary['rows']]==[13,37,73]
    deltas=[]
    for row in summary['rows']:
        correct,removed={},{}
        for method in ('scaled','raw'):
            record=ROOT/f"results/integration/predictions/{method}_s{row['seed']}.npz"
            assert digest(record)==row[method]['prediction_sha256']
            with np.load(record) as a:
                assert np.array_equal(a['ids'],ids) and np.array_equal(a['labels'],labels)
                assert a['mask'].shape==(12,12) and set(np.unique(a['mask']))=={0,1}
                removed[method]=a['mask']==0
                assert int(removed[method].sum())==72
                logits=a['logits'].astype(float)
                assert logits.shape==(len(ids),2) and np.isfinite(logits).all()
                ce=logsumexp(logits,axis=1)-logits[np.arange(len(ids)),labels]
                np.testing.assert_allclose(ce,a['losses'],atol=2e-6)
                correct[method]=(logits.argmax(axis=1)==labels).astype(int)
                assert int(correct[method].sum())==row[method]['correct']
        assert int((removed['raw'] & removed['scaled']).sum())==row['shared_removed_heads']
        deltas.append(correct['raw']-correct['scaled'])
    difference=100*np.mean(deltas,axis=0)
    np.testing.assert_allclose(difference.mean(),summary['mean_raw_minus_scaled_pp'])
    np.testing.assert_allclose(paired_ci(difference),summary['paired_95_pp'])
    provenance=load('team_study/provenance.json')
    for name,info in provenance['files'].items():
        assert digest(ROOT/'team_study'/name)==info['sha256'],name
    team=load('results/integration/team_comparisons.json')
    assert team['commit']==provenance['commit'] and team['nmt_sizes']['val']==1014
    for row in team['nmt_roles']:
        index=row['removed'].index(24)
        assert row['bleu'][index]==row['half_bleu']
        assert abs(row['bleu'][0]-row['half_bleu']-row['half_loss_bleu'])<1e-10
    return team

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true',
                        help='Update the audit record after a local LaTeX build.')
    options = parser.parse_args()
    if not __debug__:
        parser.error('Use standard Python without -O so all checks run.')
    masks=load('results/masks.json');evaluation=load('results/evaluation.json')
    assert len(masks)==80 and set(masks)==set(evaluation)
    frame=pd.read_parquet(ROOT/'data/sst2/validation.parquet')
    ids,y=frame.idx.to_numpy(),frame.label.to_numpy()
    max_loss_error=0.
    for name,meta in masks.items():
        z=np.load(ROOT/f'results/predictions/{name}.npz')
        assert np.array_equal(z['ids'],ids) and np.array_equal(z['labels'],y),name
        assert z['logits'].shape==(872,2) and np.isfinite(z['logits']).all(),name
        assert np.array_equal(z['mask'],meta['mask']),name
        assert int(np.sum(z['mask']==0))==meta['pruned'],name
        assert set(np.unique(z['mask'])).issubset({0,1}),name
        ce=logsumexp(z['logits'].astype(float),axis=1)-z['logits'][np.arange(len(y)),y]
        max_loss_error=max(max_loss_error,float(np.abs(ce-z['losses']).max()))
        assert np.allclose(ce,z['losses'],atol=2e-6),name
        assert abs(float((z['logits'].argmax(-1)==y).mean())-evaluation[name]['accuracy'])<1e-12,name
        assert abs(float(z['losses'].mean())-evaluation[name]['loss'])<1e-7,name
    # Saved samples are disjoint. Exact-text exclusion is rechecked when the
    # training input is available; the compact archive omits that larger file.
    splits=load('data/splits.json');seen=set()
    for name,rows in splits.items():
        assert len(rows)==(512 if name=='selection' else 128)
        assert not seen.intersection(rows) and len(rows)==len(set(rows)),name
        seen.update(rows)
    if (ROOT/'data/sst2/train.parquet').exists():
        train=pd.read_parquet(ROOT/'data/sst2/train.parquet').set_index('idx')
        canonical=lambda s:re.sub(r'\s+',' ',s.lower()).strip()
        validation_text=set(frame.sentence.map(canonical));sample_text=set()
        for name,rows in splits.items():
            subset=train.loc[rows];texts=set(subset.sentence.map(canonical))
            assert len(texts)==len(rows) and not sample_text.intersection(texts)
            assert not validation_text.intersection(texts)
            assert subset.label.value_counts().to_dict()=={0:len(rows)//2,1:len(rows)//2}
            sample_text.update(texts)
    for seed in [13,37,73]:
        ce=np.load(ROOT/f'results/scores/calibration_{seed}.npz')
        margin=np.load(ROOT/f'results/scores/margin_{seed}.npz')
        assert np.array_equal(ce['ids'],splits[f'calibration_{seed}'])
        assert np.array_equal(ce['ids'],margin['ids'])
        assert np.allclose(np.abs(ce['gradient']).mean(0),ce['raw'])
        assert np.allclose(np.abs(margin['gradient']).mean(0),margin['raw'])
    selected=load('results/selection.json');benchmark=load('results/benchmark.json')
    assert benchmark['mask']==selected['chosen'] and benchmark['all_saved_predictions_equal']
    assert benchmark['environment']['torch_threads']==4
    assert all(len(x['times_ms'])==40 for x in benchmark['rows']) and len(benchmark['rows'])==12
    assert load('results/verification.json')['all_passed']
    assert np.load(ROOT/'results/single_head.npz')['loss_changes'].shape==(12,12,64)
    team=audit_follow_up(ids,y)
    pictured=audit_pictured_heads()
    trace=audit_gate_sweep()
    vector_figures=audit_report_art()
    pdfs={}
    for name in ['capstone_report','capstone_slides']:
        p=ROOT/f'output/pdf/{name}.pdf';reader=PdfReader(p)
        text='\n'.join(page.extract_text() or '' for page in reader.pages)
        assert len(reader.pages)>0 and '??' not in text, name
        assert not re.search(r'\b(TODO|TBD|MISSING|FIXME|nan)\b',text),name
        with fitz.open(p) as doc:
            pages=[' '.join(page.get_text().replace('\u2011','-').replace('\u2010','-').split()) for page in doc]
            assert all(len(s.strip())>80 for s in pages),name
            complete=' '.join(' '.join(pages).split())
            for token in ['39.16','9.13','1.72','58']:
                assert token in complete,(name,token)
        if name=='capstone_slides':
            assert len(reader.pages)==10 and 'Layer scaling' in pages[7]
            assert 'hardly satisfying' in pages[0] and 'Weighted output' in pages[1]
            assert '0.634' in pages[5] and '0.048' in pages[5]
            assert 'English to German' in pages[6] and '9.13' in pages[6]
        else:
            assert 'References' in pages[-1]
            with fitz.open(p) as doc:
                assert not any(pg.get_images() for pg in doc)
                assert all(doc.extract_font(ref)[-1] for pg in doc for ref,*_ in pg.get_fonts())
            assert all(s in complete for s in ('0.643','1.460','0.817','0.812','41 gate values'))
            first=' '.join(pages[0].split())
            assert '1 Introduction' in first and 'Stanford Sentiment' in first and 'Multi30k' in first
            assert 'hardly' in first and 'oh come on' not in first
            for heading in ('Background and notation', 'Experimental design','Choosing the removal budget',
                            'Discussion and conclusion','Verification and reproducibility'):
                assert heading in complete,heading
            for margin in pictured:
                assert f'{margin:.3f}' in complete
            for i in range(1,10):
                mentions=[n for n,page in enumerate(pages,1) for m in re.finditer(rf'\bFigure\s+{i}\b',page)]
                assert len(mentions)>=2 and len(set(mentions))==1,(i,mentions)
        pdfs[name]={'pages':len(reader.pages),'bytes':p.stat().st_size,'sha256':digest(p)}
    # A fresh checkout has the final PDFs and the reference hashes, but no TeX log.
    build = ROOT / 'tmp/latex'
    local_report = build / 'report.pdf'
    if local_report.exists() and digest(local_report) == pdfs['capstone_report']['sha256']:
        log = (build / 'report.log').read_text(encoding='utf-8', errors='replace')
        assert not re.search(r'Undefined control sequence|There were undefined|Citation .* undefined|Reference .* undefined|Overfull \\[hv]box',log)
        print('Checked the log for the local report build.')
    elif options.record:
        parser.error('Build the report with python src/build_report.py before recording an audit.')
    else:
        assert pdfs == load('results/submission_audit.json')['pdfs'], 'Submitted PDF checksum mismatch'
        print('Verified the submitted report and slide checksums.')
    for path in (ROOT/'src').glob('*.py'):py_compile.compile(str(path),doraise=True)
    slide_data=load('slides/deck_data.json')
    assert all(k in slide_data for k in ['maps','curve','margin','bridge','cases','roles','chosen'])
    assert slide_data['roles']==team['nmt_roles']
    native=load('slides/deck_snapshot.json')['slides']
    assert len(native)==10 and all(slide['notesSlide'] for slide in native)
    assert all(next(e for e in s['elements'] if e['name']=='Title')['textStyle']['typeface']=='Source Sans 3'
               for s in native)
    assert sum('Row ' in e.get('name','') for e in native[3]['elements'])==2*14*14
    assert all(not any('imageReference' in e for e in s['elements']) for s in native)
    assert all(any('shape' in e for e in slide['elements']) for slide in native)
    with fitz.open(ROOT/'report/figures/A1_all_attention_heads.pdf') as atlas:
        assert len(atlas)==12 and all(not pg.get_images() for pg in atlas)
        for i,page in enumerate(atlas,1):
            words=page.get_text()
            assert f'Layer {i} of 12' in words and all(f'Head {h}\n' in words for h in range(1,13))
    audited_inputs=[]
    for name,info in load('data/input_manifest.json')['files'].items():
        path=ROOT/name
        if path.exists():
            assert path.stat().st_size==info['bytes'] and digest(path)==info['sha256'],name
            audited_inputs.append(name)
    result={'all_passed':True,'evaluated_configurations':len(masks),
            'additional_paired_bert_configurations':6,'translation_training_checkpoints':1,
            'verified_team_commit':team['commit'],
            'unique_masks':len({np.array(x['mask']).tobytes() for x in masks.values()}),
            'evaluation_rows_per_configuration':872,'max_recomputed_loss_error':max_loss_error,
            'gate_sweep':trace,'vector_report_figures':vector_figures,
            'pictured_bert_margins':pictured,'pdfs':pdfs,'input_hashes_verified':audited_inputs,
            'note':'Visual review of every report page and slide is performed separately; this audit checks numerical and structural integrity.'}
    if options.record:
        (ROOT/'results/submission_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
