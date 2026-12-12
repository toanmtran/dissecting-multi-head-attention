"""Derive every reported summary from saved per-example outputs."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from uncertainty import paired_ci

ROOT=Path(__file__).resolve().parents[1]
SEEDS=[13,37,73]


def load_json(path):
    return json.loads((ROOT/path).read_text(encoding='utf-8'))


def write_json(path,content):
    p=ROOT/path;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(content,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def prediction(name):
    return dict(np.load(ROOT/f'results/predictions/{name}.npz'))


def normalize(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)


def calibration_diagnostics():
    rows=[]
    scores={}
    contribution={}
    for method,file in [('taylor','calibration'),('margin','margin')]:
        scores[method]=[];contribution[method]=[]
        for seed in SEEDS:
            z=np.load(ROOT/f'results/scores/{file}_{seed}.npz')
            scores[method].append(normalize(z['raw']).flatten())
            c=np.abs(z['gradient']).sum((1,2))
            curve=np.r_[0,np.cumsum(np.sort(c)[::-1])/c.sum()]
            contribution[method].append(curve.tolist())
            # Effective sample size of scalar gradient contributions.
            ess=c.sum()**2/(c*c).sum()
            rows.append({'method':method,'seed':seed,'top1_share':float(curve[1]),
                         'top5_share':float(curve[5]),'effective_n':float(ess)})
    rank_correlations={}
    for method,seq in scores.items():
        matrix=np.eye(3)
        for i in range(3):
            for j in range(i):matrix[i,j]=matrix[j,i]=float(spearmanr(seq[i],seq[j]).statistic)
        rank_correlations[method]=matrix.tolist()
    result={'concentration':rows,'cumulative_contribution':contribution,'rank_correlations':rank_correlations}
    z=np.load(ROOT/'results/scores/calibration_13.npz')
    rho=float(spearmanr(z['entropy'].mean(0).flatten(),normalize(z['raw']).flatten()).statistic)
    result['entropy_importance_spearman']=rho
    patterns=[]
    for key,label in [('special_mass','Special-token mass'),('self_mass','Self attention'),('neighbor_mass','Adjacent-token mass')]:
        values=z[key].mean(0)
        l,h=np.unravel_index(values.argmax(),values.shape)
        order=np.argsort(z['raw'][l],kind='stable')
        patterns.append({'statistic':label,'layer':int(l+1),'head':int(h+1),
                         'mean_mass':float(values[l,h]),
                         'importance_rank_within_layer':int(np.flatnonzero(order==h)[0]+1)})
    result['pattern_extrema']=patterns
    if (ROOT/'results/single_head.npz').exists():
        one=np.load(ROOT/'results/single_head.npz')
        magnitude=np.abs(one['loss_changes']).mean(-1)
        signed=one['loss_changes'].mean(-1)
        result['single_head']={'n':int(one['loss_changes'].shape[-1]),
             'importance_vs_absolute_loss_rho':float(spearmanr(z['raw'].flatten(),magnitude.flatten()).statistic),
             'importance_vs_signed_loss_rho':float(spearmanr(z['raw'].flatten(),signed.flatten()).statistic),
             'entropy_vs_absolute_loss_rho':float(spearmanr(z['entropy'].mean(0).flatten(),magnitude.flatten()).statistic),
             'head_absolute_loss_change':magnitude.tolist(),'head_signed_loss_change':signed.tolist(),
             'head_accuracy_change':one['accuracy_changes'].tolist()}
    write_json('results/calibration_analysis.json',result)
    return result


def evaluation_summary():
    if not (ROOT/'results/evaluation.json').exists(): return None
    evaluation=load_json('results/evaluation.json')
    base=prediction('baseline')
    labels=base['labels'];basecorrect=base['logits'].argmax(-1)==labels
    rows=[]
    for name,info in evaluation.items():
        z=prediction(name)
        assert np.array_equal(z['labels'],labels)
        assert np.array_equal(z['ids'],base['ids'])
        assert np.count_nonzero(z['mask']==0)==info['pruned']
        correct=z['logits'].argmax(-1)==labels
        delta=correct.astype(int)-basecorrect.astype(int)
        lo,hi=paired_ci(delta)
        row={'name':name,**info,'accuracy_pp':float(correct.mean()*100),
             'delta_pp':float(delta.mean()*100),'delta_ci_low_pp':100*lo,'delta_ci_high_pp':100*hi,
             'lost_correct':int(np.sum(basecorrect&~correct)),
             'recovered_errors':int(np.sum(~basecorrect&correct)),
             'prediction_changes':int(np.sum(z['logits'].argmax(-1)!=base['logits'].argmax(-1)))}
        rows.append(row)
    table=pd.DataFrame(rows)
    table.to_csv(ROOT/'results/evaluation_summary.csv',index=False)
    comparison=[]
    for seed in SEEDS:
        for k in [72,115]:
            mn,sn=f'margin_s{seed}_k{k}',f'static_s{seed}_k{k}'
            if mn not in evaluation or sn not in evaluation:continue
            m=prediction(mn)['logits'].argmax(-1)==labels
            s=prediction(sn)['logits'].argmax(-1)==labels
            delta=m.astype(int)-s.astype(int)
            ci=paired_ci(delta)
            comparison.append({'seed':seed,'pruned':k,'gain_pp':100*float(delta.mean()),
                               'ci_low_pp':100*ci[0],'ci_high_pp':100*ci[1]})
    result={'n':len(labels),'baseline_correct':int(basecorrect.sum()),
            'baseline_accuracy':float(basecorrect.mean()),'baseline_ci':paired_ci(basecorrect.astype(int)),
            'margin_vs_static':comparison,'rows':rows}
    mean_comparison=[]
    if len(comparison)==6:
        for k in [72,115]:
            differences=[]
            for seed in SEEDS:
                m=prediction(f'margin_s{seed}_k{k}')['logits'].argmax(-1)==labels
                s=prediction(f'static_s{seed}_k{k}')['logits'].argmax(-1)==labels
                differences.append(m.astype(int)-s.astype(int))
            per_sentence=np.mean(differences,axis=0)
            lo,hi=paired_ci(per_sentence)
            mean_comparison.append({'pruned':k,'gain_pp':100*float(per_sentence.mean()),
                                    'ci_low_pp':100*lo,'ci_high_pp':100*hi,
                                    'scope':'Descriptive sentence bootstrap conditional on the three fixed calibration masks; no independent resampling of masks.'})
    result['margin_mean_comparison']=mean_comparison
    confidence=[]
    for name in ['baseline','iterative_s13_k72','iterative_s13_k115']:
        if name not in evaluation:continue
        z=prediction(name)
        confidence.append({'name':name,'mean_loss_on_baseline_correct':float(z['losses'][basecorrect].mean()),
                           'mean_loss_on_baseline_errors':float(z['losses'][~basecorrect].mean()),
                           'mean_absolute_logit_margin':float(np.abs(z['logits'][:,1]-z['logits'][:,0]).mean())})
    result['fixed_cohort_confidence']=confidence
    write_json('results/analysis.json',result)
    return result


def failure_analysis():
    if not (ROOT/'results/selection.json').exists() or not (ROOT/'results/evaluation.json').exists():return
    chosen=load_json('results/selection.json')['chosen']
    if not (ROOT/f'results/predictions/{chosen}.npz').exists():return
    frame=pd.read_parquet(ROOT/'data/sst2/validation.parquet')
    names=['baseline',chosen,'iterative_s13_k115','margin_s13_k115']
    names=list(dict.fromkeys(n for n in names if (ROOT/f'results/predictions/{n}.npz').exists()))
    data={n:prediction(n) for n in names}
    base=data['baseline'];y=base['labels']
    texts=frame.set_index('idx').loc[base['ids']].sentence.tolist()
    tokens=[len(x.split()) for x in texts]
    masks={
        'All sentences':np.ones(len(y),dtype=bool),
        'Negation marker':np.array([bool(re.search(r"\b(no|not|never|neither|nor|nothing|without)\b|n\s*'\s*t",x.lower())) for x in texts]),
        'Contrast marker':np.array([bool(re.search(r'\b(but|although|though|however|yet)\b',x.lower())) for x in texts]),
        'Long (25+ words)':np.array(tokens)>=25,
        'Short (<25 words)':np.array(tokens)<25,
    }
    groups=[]
    for name,mask in masks.items():
        group={'group':name,'n':int(mask.sum())}
        for method,z in data.items():
            c=z['logits'].argmax(-1)==y
            b=base['logits'].argmax(-1)==y
            delta=(c.astype(int)-b.astype(int))[mask]
            lo,hi=paired_ci(delta)
            group[method]={'accuracy_pp':100*float(c[mask].mean()),
                           'delta_pp':100*float(delta.mean()),
                           'ci_low_pp':100*lo,'ci_high_pp':100*hi,
                           'lost_correct':int(np.sum(mask&b&~c)),
                           'recovered_errors':int(np.sum(mask&~b&c))}
        groups.append(group)
    # Transparent deterministic case selection: shortest item (then original ID)
    # within four transition categories at the selected operating point.
    pruned=data[chosen]['logits'].argmax(-1);bp=base['logits'].argmax(-1)
    cases=[]
    categories={'Preserved success':(bp==y)&(pruned==y),'New error':(bp==y)&(pruned!=y),
                'Recovered error':(bp!=y)&(pruned==y),'Persistent error':(bp!=y)&(pruned!=y)}
    for category,mask in categories.items():
        candidates=np.flatnonzero(mask)
        if not len(candidates):continue
        j=min(candidates,key=lambda i:(tokens[i],int(base['ids'][i])))
        def positive_prob(z):
            s=float(z['logits'][j,1]-z['logits'][j,0])
            return float(1/(1+np.exp(-s)))
        cases.append({'category':category,'id':int(base['ids'][j]),'text':texts[j],
                      'label':int(y[j]),'baseline_positive_probability':positive_prob(base),
                      'pruned_positive_probability':positive_prob(data[chosen]),
                      'baseline_prediction':int(bp[j]),'pruned_prediction':int(pruned[j])})
    write_json('results/failure_analysis.json',{'chosen':chosen,'groups':groups,'cases':cases,
                'selection_rule':'Shortest whitespace-token sentence, then smallest original index, in each transition category.'})


def main():
    inventory={}
    for path in sorted((ROOT/'results/scores').glob('*.npz')):
        z=np.load(path)
        measured=bool(z['attention_statistics_measured']) if 'attention_statistics_measured' in z else path.stem=='calibration_13'
        inventory[path.name]={'examples':len(z['ids']),
            'derivative_target':'positive-minus-negative logit margin' if path.stem.startswith('margin') else 'cross-entropy',
            'attention_statistics_measured':measured}
    write_json('results/score_inventory.json',{'files':inventory,
        'note':'Attention entropy and routing-mass statistics were requested only for calibration_13. In other loss-gradient archives, their preallocated zero arrays are unmeasured placeholders, not observations. All gate gradients are measured.'})
    cal=calibration_diagnostics()
    result=evaluation_summary()
    failure_analysis()
    print('Calibration rank correlations:',json.dumps(cal['rank_correlations']))
    if result:print('Evaluation masks summarized:',len(result['rows']))


if __name__=='__main__':main()
