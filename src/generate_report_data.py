"""Generate the report's numerical content from a complete, verified run."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'report/generated'
METHODS=[('iterative','Iterative Taylor'),('static','Static Taylor'),
         ('raw','No score normalization'),('cancelled','Absolute after averaging'),
         ('floor1','One head/layer minimum'),('reverse','Highest scores first'),
         ('margin','Margin sensitivity'),('random','Random')]


def load(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
def write(name,text):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/f'{name}.tex').write_text(text.strip()+'\n',encoding='utf-8')
def esc(s):
    return ''.join({'&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_',
                    '{':r'\{','}':r'\}'}.get(c,c) for c in str(s))
def f(x,d=2):return f'{float(x):.{d}f}'
def sign(x,d=2):return f'{float(x):+.{d}f}'
def sci(x):
    a,b=f'{float(x):.2e}'.split('e')
    return a+r'\times10^{'+str(int(b))+'}'
def avg_sd(values,d=2):
    v=np.asarray(values)
    return f(v.mean(),d)+(r' $\pm$ '+f(v.std(ddof=1),d) if len(v)>1 else '')
def table(caption,label,cols,header,rows,small='small'):
    return '\n'.join([r'\begin{table}[htbp]','\\centering\\'+small,
        r'\caption{'+caption+'}',r'\label{'+label+'}',
        r'\begin{tabular}{@{}'+cols+r'@{}}',r'\toprule',
        ' & '.join(header)+r' \\',r'\midrule',
        *[' & '.join(map(str,row))+r' \\' for row in rows],
        r'\bottomrule',r'\end{tabular}',r'\end{table}'])


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extended',action='store_true',help='Also generate detailed BERT-only diagnostics.')
    args=parser.parse_args()
    a=load('results/analysis.json');cal=load('results/calibration_analysis.json')
    masks=load('results/masks.json');evaluated=load('results/evaluation.json')
    assert len(masks)==80 and set(masks)==set(evaluated), 'Complete all 80 fixed masks first.'
    assert set(x['name'] for x in a['rows'])==set(masks), 'Rerun analyze_results.py.'
    assert len(a['margin_vs_static'])==6 and 'single_head' in cal
    b=load('results/benchmark.json');v=load('results/verification.json')
    assert v['all_passed'] and b['all_validation_predictions_equal'] and b['all_saved_predictions_equal']
    assert (ROOT/'results/illustration_attention.npz').exists()
    sel=load('results/selection.json');fail=load('results/failure_analysis.json')
    data=pd.DataFrame(a['rows']);by=data.set_index('name')
    base=by.loc['baseline'];chosen=by.loc[sel['chosen']]
    groups={x['group']:x for x in fail['groups']}
    def mean(method,k,key='accuracy_pp'):
        return float(data[(data.method==method)&(data.pruned==k)][key].mean())
    def row(method,k,seed=13):return by.loc[f'{method}_s{seed}_k{k}']
    top={m:100*np.mean([x['top5_share'] for x in cal['concentration'] if x['method']==m]) for m in ['taylor','margin']}
    rho={m:np.array(cal['rank_correlations'][m])[np.tril_indices(3,-1)].mean() for m in ['taylor','margin']}
    nums={'BaseAccuracy':f(base.accuracy_pp),'BaseCorrect':str(a['baseline_correct']),
        'BaseLoss':f(base.loss,3),'IterHalfAccuracy':f(row('iterative',72).accuracy_pp),
        'IterHalfLoss':f(row('iterative',72).loss,3),'IterExtremeAccuracy':f(row('iterative',126).accuracy_pp),
        'ChosenHeads':str(sel['chosen_pruned']),'ChosenFraction':f(100*sel['chosen_pruned']/144,1),
        'SelectionBase':f(sel['results']['baseline']['accuracy']*100),
        'SelectionChosen':f(sel['results'][sel['chosen']]['accuracy']*100),
        'ChosenAccuracy':f(chosen.accuracy_pp),'ChosenDelta':sign(chosen.delta_pp),
        'ChosenCILow':sign(chosen.delta_ci_low_pp),'ChosenCIHigh':sign(chosen.delta_ci_high_pp),
        'ChosenLost':str(int(chosen.lost_correct)),'ChosenRecovered':str(int(chosen.recovered_errors)),
        'ChosenFlips':str(int(chosen.prediction_changes)),
        'TaylorTopFive':f(top['taylor'],1),'MarginTopFive':f(top['margin'],1),
        'TaylorRankRho':f(rho['taylor']),'MarginRankRho':f(rho['margin']),
        'EntropyImportanceRho':f(cal['entropy_importance_spearman'],3),
        'HostHardware':esc(b['hardware']),
        'HostPython':esc(b['environment']['python']),
        'HostTorch':esc(b['environment']['torch']),
        'HostTransformers':esc(b['environment']['transformers']),
        'HostNumpy':esc(b['environment']['numpy']),
        'LongDelta':sign(groups['Long (25+ words)'][sel['chosen']]['delta_pp']),
        'ContrastDelta':sign(groups['Contrast marker'][sel['chosen']]['delta_pp'])}
    write('numbers','\n'.join('\\newcommand{\\'+k+'}{'+s+'}' for k,s in nums.items()))
    if not args.extended:
        print('Generated the BERT numbers used by the combined report.')
        return
    special,next_to=cal['pattern_extrema'][0],cal['pattern_extrema'][2]
    one=cal['single_head']
    write('attention_text','The calibration sample provides a broader check than one sentence. '
        'Layer '+str(next_to['layer'])+', head '+str(next_to['head'])+' assigns '+f(100*next_to['mean_mass'],1)+
        r'\% of content-query attention to the immediately preceding or following token, on average. '
        'Layer '+str(special['layer'])+', head '+str(special['head'])+' assigns '+f(100*special['mean_mass'],1)+
        r'\% to \texttt{[CLS]} and \texttt{[SEP]} combined, yet has the lowest Taylor score within its layer. '
        r'These statistics describe routing; they do not label heads as syntactic or semantic. '
        'Across the independent single-head interventions, raw Taylor importance correlates '+
        '$\\rho='+f(one['importance_vs_absolute_loss_rho'])+'$ with mean absolute loss change, compared with '+
        '$\\rho='+f(one['entropy_vs_absolute_loss_rho'])+r'$ for attention entropy. '
        r'The intervention target is a different, fixed selection sample, so the comparison measures transfer of the sensitivity ranking.')
    gains={k:[x['gain_pp'] for x in a['margin_vs_static'] if x['pruned']==k] for k in [72,115]}
    gain80=float(np.mean(gains[115]))
    write('abstract',r'''Multi-head attention distributes computation across learned token interactions,
but the number of heads used during training need not equal the number needed at inference.
We reproduce Taylor-based head pruning in a frozen BERT sentiment classifier on GLUE SST-2,
verify the attention implementation numerically, and visualize all 144 heads.
Removing 43 heads preserves the full model's \BaseAccuracy\% aggregate accuracy, although
20 predictions change. A training-derived operating rule removes \ChosenHeads\ heads and
reaches \ChosenAccuracy\%; its paired uncertainty does not establish accuracy equivalence.
Controlled ablations separate score normalization, gradient cancellation, ranking updates,
and layer-survival constraints. Calibration analysis reveals that five of 128 examples
contribute about \TaylorTopFive\% of loss-gradient sensitivity. A binary-logit-margin
score reduces this concentration to \MarginTopFive\% and is tested at matched budgets.
At 79.9\% removal its mean accuracy difference from static loss Taylor is '''+sign(gain80)+r''' pp
across three calibration samples. Physical pruning and CPU timings complete the distinction
between fewer active heads and lower computational cost. All results use saved predictions,
fixed splits, and frozen weights; no pretraining or fine-tuning is repeated.''')

    summary=[]
    for name in ['baseline','iterative_s13_k43',sel['chosen'],'iterative_s13_k72','iterative_s13_k115']:
        z=by.loc[name];interval='---' if name=='baseline' else '$['+sign(z.delta_ci_low_pp)+', '+sign(z.delta_ci_high_pp)+']$'
        summary.append([str(int(z.pruned)),f(z.accuracy_pp),sign(z.delta_pp),interval,f(z.loss,3)])
    write('main_comparison',table(r'Selected points on the iterative path. Changes and paired 95\% intervals are relative to the full model; pp means percentage points.',
          'tab:main','rrrrr',['Heads removed',r'Accuracy (\%)',r'$\Delta$ (pp)',r'95\% interval (pp)','Loss'],summary))
    confidence={x['name']:x for x in a['fixed_cohort_confidence']}
    cb,cp=confidence['baseline'],confidence['iterative_s13_k72']
    write('confidence_text',r'\paragraph{Accuracy and cross-entropy.} '
        r"At 50\% removal, accuracy decreases while cross-entropy improves. Holding the full model's cohorts fixed, mean loss on its 67 errors falls from "+
        f(cb['mean_loss_on_baseline_errors'],2)+' to '+f(cp['mean_loss_on_baseline_errors'],2)+
        ' nats; loss on its 805 correct decisions rises from '+f(cb['mean_loss_on_baseline_correct'],3)+' to '+f(cp['mean_loss_on_baseline_correct'],3)+
        ' nats. The improvements on originally wrong examples outweigh the added loss on original successes. Mean absolute logit margin also decreases from '+
        f(cb['mean_absolute_logit_margin'],2)+' to '+f(cp['mean_absolute_logit_margin'],2)+
        '. Thus the lower loss reflects changed probability assignments, not a higher fraction of correct labels.')

    comparison=[]
    for k in [72,115]:
        values=gains[k]
        ci=next(x for x in a['margin_mean_comparison'] if x['pruned']==k)
        comparison.append(f'At {100*k/144:.1f}'+r'\% removal, the mean matched accuracy change is '+sign(np.mean(values))+
            r' pp, with descriptive paired 95\% interval $['+sign(ci['ci_low_pp'])+', '+sign(ci['ci_high_pp'])+
            r']$ pp; individual seed gains range from '+sign(min(values))+' to '+sign(max(values))+r' pp.')
    positive=sum(x['gain_pp']>0 for x in a['margin_vs_static'])
    lower_positive=sum(x['ci_low_pp']>0 for x in a['margin_vs_static'])
    conclusion=(r'The extension improves all six observed comparisons.' if positive==6 else
                f'The extension improves {positive} of the six observed comparisons; its benefit is not uniform.')
    interval_statement=('One of six per-seed intervals lies wholly above zero. ' if lower_positive==1 else
                        f'{lower_positive} of six per-seed intervals lie wholly above zero. ')
    write('extension_text',' '.join(comparison)+'\n'+conclusion+' '+
          interval_statement+
          r"For the mean-effect intervals, we first average each sentence's correctness difference over the three calibration masks, then resample sentences. "
          r'These intervals condition on those masks and do not cover new calibration draws or fine-tuning runs. The comparisons are exploratory and not adjusted for multiple testing.')

    rows=[]
    for method,label in METHODS:
        cells=[label]
        for k in [72,115]:cells.append(avg_sd(data[(data.method==method)&(data.pruned==k)].accuracy_pp))
        rows.append(cells)
    write('ablation_table',table(r'Accuracy (\%) at matched budgets. Values are mean $\pm$ sample standard deviation over three calibration samples or random orders. Iterative Taylor has one calibration path. The full-model reference is '+f(base.accuracy_pp)+r'\%.',
        'tab:ablation','lrr',['Method',r'50.0\% removed',r'79.9\% removed'],rows))
    # These statements quantify each intervention without treating seed spread as a CI.
    pieces=[]
    for method,label in [('raw','Omitting layer score normalization'),('cancelled','Taking the absolute value after averaging')]:
        changes=[mean(method,k)-mean('static',k) for k in [72,115]]
        pieces.append(label+' changes mean accuracy by '+sign(changes[0])+' and '+sign(changes[1])+r' pp at 50.0\% and 79.9\% removal, respectively.')
    identical=all(masks[f'floor1_s{s}_k{k}']['mask']==masks[f'static_s{s}_k{k}']['mask'] for s in [13,37,73] for k in [72,115])
    if identical:
        pieces.append('The one-head-per-layer safeguard changes none of the six static masks: each already retains a head in every layer. This ablation is inactive at these budgets and provides no evidence for an additional protective benefit.')
    else:
        pieces.append('The one-head-per-layer safeguard changes mean accuracy by '+sign(mean('floor1',72)-mean('static',72))+' and '+sign(mean('floor1',115)-mean('static',115))+r' pp at the two budgets.')
    pieces.append('Recomputing scores on the seed-13 path changes accuracy relative to its static counterpart by '+
                  sign(row('iterative',72).accuracy_pp-row('static',72).accuracy_pp)+' and '+
                  sign(row('iterative',115).accuracy_pp-row('static',115).accuracy_pp)+r' pp. This comparison isolates updating, but uses only one calibration path.')
    pieces.append('Removing high-scoring heads first yields mean accuracies '+f(mean('reverse',72))+r'\% and '+f(mean('reverse',115))+r'\%; random removal yields '+f(mean('random',72))+r'\% and '+f(mean('random',115))+r'\%. These controls test whether the ranking carries useful information, separately from whether many heads are removable.')
    if mean('raw',72)>mean('margin',72):
        pieces.append('Margin sensitivity is not uniformly the strongest scoring choice: unnormalized loss Taylor reaches '+f(mean('raw',72))+r'\% at 50\% removal, compared with '+f(mean('margin',72))+r'\% for margin sensitivity. Its consistent gain over the standard static criterion should therefore not be read as dominance over every ablation.')
    write('ablation_text','\n\n'.join(pieces))

    cases=[]
    probability=lambda x: r'$<0.001$' if 0<float(x)<.0005 else f(x,3)
    for c in fail['cases']:
        cases.append([esc(c['category']),esc(c['text'].strip()),'Pos.' if c['label'] else 'Neg.',probability(c['baseline_positive_probability']),probability(c['pruned_positive_probability'])])
    write('cases',table('Prediction transitions at the selected mask. Each row is the shortest sentence (then lowest original row ID) in its transition category. $p_+$ is positive-class probability.',
        'tab:cases',r'p{.18\linewidth}p{.43\linewidth}rrr',['Transition','Sentence','Gold',r'$p_+$ full',r'$p_+$ pruned'],cases))

    tim=pd.DataFrame(b['rows']);speeds=[]
    for batch,length in [(1,32),(8,32),(1,64),(8,64)]:
        z=tim[(tim.batch_size==batch)&(tim.padded_length==length)].set_index('implementation')
        speeds.append(float(z.loc['dense','median_ms']/z.loc['physical','median_ms']))
    representative=tim[(tim.batch_size==8)&(tim.padded_length==32)].set_index('implementation')
    write('efficiency_text','The selected mask removes '+str(b['pruned_heads'])+' heads but only '+
          f(100*b['parameter_reduction_fraction'],1)+r'\% of all model parameters: '+f(b['dense_parameters']/1e6,2)+' million becomes '+f(b['physical_parameters']/1e6,2)+
          r' million. Embeddings, feed-forward layers, and other parameters remain. FP32 parameter storage decreases from '+f(b['dense_weights_mib'],1)+' to '+f(b['physical_weights_mib'],1)+
          r' MiB; this is not a measurement of peak process memory. Each removed head deletes $4dd_h+3d_h=196{,}800$ projection parameters.'+'\n\n'+
          r'The physically pruned model preserves all 872 saved label predictions, with maximum logit difference $'+sci(b['max_saved_prediction_logit_error'])+
          r'$. Across the four timed shapes, the dense-to-pruned median latency ratio ranges from '+f(min(speeds))+' to '+f(max(speeds))+r'$\times$. For batch 8 and padded length 32, dense, masked, and structural medians are '+
          ', '.join(f(representative.loc[m,'median_ms'],1) for m in ['dense','masked','physical'])+r' ms, respectively. Head removal reduces only part of BERT; runtime gains depend on matrix shape and the CPU implementation.')

    write('conclusion',r'''Taylor pruning removes 43 of 144 heads with unchanged aggregate accuracy, but changes
20 predictions. At the selected 58-head removal, accuracy falls 1.03 pp and physical pruning
removes 10.5\% of model parameters. The measured CPU speedup is '''+f(min(speeds))+'--'+f(max(speeds))+r'''$\times$
on the four tested shapes. Margin sensitivity removes the binary-loss confidence factor,
reduces calibration concentration, and improves static Taylor by a mean '''+sign(gain80)+r''' pp
at 79.9\% removal; uncertainty remains substantial for individual calibration samples.
These results support conditional redundancy and show why the scoring target matters.
They concern inference in one frozen BERT classifier and do not establish how many heads
are needed during training or in machine translation.''')

    fd=v['finite_difference']
    write('verification','Custom and reference logits and attention matrices agree exactly on the verification inputs. Batched and separate-example gate derivatives differ by at most $'+sci(v['max_gradient_error_batch_vs_independent'])+r'$. For layer '+str(fd['layer_1based'])+', head '+str(fd['head_1based'])+', the analytic derivative is '+f(fd['analytical'],6)+' and the centered finite difference is '+f(fd['numerical'],6)+' at step '+f(fd['epsilon'],3)+r'. The verification example uses an opposed synthetic label to avoid a vacuous near-zero derivative check. The toy physical-pruning comparison differs by at most $'+sci(v['max_logit_error_physical'])+r'$; the selected operating mask is separately checked over all 872 evaluation rows. All assertions pass.')
    allrows=[]
    for method,label in METHODS:
        seeds=[13] if method=='iterative' else [13,37,73]
        for j,seed in enumerate(seeds):
            z1,z2=row(method,72,seed),row(method,115,seed)
            allrows.append([label if j==0 else '',str(seed),f(z1.accuracy_pp),f(z2.accuracy_pp),f(z1.loss,3),f(z2.loss,3)])
    write('complete_ablation',table('All fixed-budget runs. Accuracies are percentages; cross-entropies are in nats. Seeds identify calibration samples, except for random masks. No recovery training is used.',
       'tab:complete','lrrrrr',['Method','Seed',r'Acc. 50\%',r'Acc. 79.9\%',r'CE 50\%',r'CE 79.9\%'],allrows))
    subrows=[]
    for group in fail['groups']:
        z=group[sel['chosen']]
        subrows.append([esc(group['group']),str(group['n']),f(group['baseline']['accuracy_pp']),f(z['accuracy_pp']),
                        '$['+sign(z['ci_low_pp'])+', '+sign(z['ci_high_pp'])+']$'])
    write('subgroups',table(r'Predefined descriptive subgroups at the selected mask. The last column is the paired 95\% interval for the accuracy change in pp. Lexical groups overlap; these comparisons do not identify a causal mechanism.',
        'tab:subgroups','lrrrr',['Group','$n$',r'Full (\%)',r'Pruned (\%)','Change interval (pp)'],subrows))
    print('Generated all report inputs from',len(a['rows']),'completed masks.')


if __name__=='__main__':main()
