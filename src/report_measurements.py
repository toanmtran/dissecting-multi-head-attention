"""Vector plots of the recorded sentiment and translation experiments."""
import json
import matplotlib as mpl
import numpy as np
from PIL import Image
from report_art import (ROOT, Drawing, WARM, GREY, SUBTLE, SILVER, INK,
                        SEA, GREEN, CLAY, BROWN, BLUE, NAVY, series, legend, guides)


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf8'))


def selection(data):
    d=Drawing(64)
    d.panel(.3,3.1,'a')
    d.panel(58,3.1,'b')
    d.panel(119,3.1,'c')
    tr=read('results/gate_trace.json')
    x=np.asarray(tr['gate'])
    y=np.asarray(tr['loss'])
    assert (tr['layer'],tr['head'])==(10,7)
    ax=d.axes(12.7,7.6,41.8,43.3)
    ax.set(xlim=(-.04,1.04),ylim=(.55,1.55),xlabel='Gate value',
           ylabel='Loss on one example',xticks=[0,.5,1],xticklabels=['0','0.5','1'],
           yticks=[.6,.8,1.,1.2,1.4])
    ax.plot(x,y[-1]+(x-1)*tr['slope_at_one'],color=SEA,lw=2.45)
    ax.scatter(x[::4],y[::4],s=23,facecolors=CLAY,edgecolors=BROWN,lw=.65,zorder=4)
    ax.text(.045,1.41,'Tangent',va='center',fontsize=9.7)
    ax.annotate('',xy=(.57,1.117),xytext=(.21,1.36),arrowprops=dict(
        arrowstyle='-|>',color=GREY,lw=.7,mutation_scale=9,connectionstyle='arc3,rad=.22'))
    ax.text(.96,.735,'Measured\nloss',va='center',ha='right',fontsize=9.7,linespacing=1)
    ax.annotate('',xy=(.4,.928),xytext=(.7,.82),arrowprops=dict(
        arrowstyle='-|>',color=GREY,lw=.7,mutation_scale=9,connectionstyle='arc3,rad=-.3'))
    results=read('results/selection.json')['results']
    budgets=data['counts']
    correct=[504]+[int(round(results[f'iterative_s13_k{k}']['accuracy']*512)) for k in budgets[1:]]
    assert max(k for k,c in zip(budgets,correct) if c>=499)==58
    ax=d.axes(72.8,7.6,42,43.3)
    ax.set(xlim=(-4,90),ylim=(494,505.3),xticks=[0,29,58,86],yticks=[495,497,499,502,504],
           xlabel='Heads removed',ylabel='Correct out of 512')
    guides(ax,y=499)
    ax.plot([58,58],[494,502],color=GREY,ls='--',lw=.86)
    ax.plot(budgets[:7],correct[:7],color=BLUE,lw=1.8)
    for k,v in zip(budgets[:7],correct[:7]):
        ax.scatter(k,v,s=33,facecolor=SEA if v>=499 else CLAY,
                   edgecolor=GREEN if v>=499 else BROWN,lw=.74,zorder=4)
    ax.text(.5,499.65,'Cutoff',fontsize=9.7)
    ax.annotate('502',xy=(58,502),xytext=(25,501.6),fontsize=9.9,
                arrowprops=dict(arrowstyle='-|>',lw=.72,color=GREY,shrinkB=4,
                                mutation_scale=8,connectionstyle='arc3,rad=-.24'))
    ax.annotate('498',xy=(72,498),xytext=(32,496),fontsize=9.9,
                arrowprops=dict(arrowstyle='-|>',lw=.72,color=GREY,shrinkB=4,
                                mutation_scale=8,connectionstyle='arc3,rad=.27'))
    mask=np.asarray(data['candidates'][1]['on'])
    assert np.sum(mask==0)==58
    x0,y0,step=128.1,11.3,2.92
    d.text(145.62,4.4,'Head',10.5)
    d.text(120.6,28.8,'Layer',10.5,rotation=90)
    d.matrix(x0,y0,12,12,step,colors=np.where(mask,SEA,'white'),
             edge=INK,grid=GREY,linewidth=.43)
    for i in (0,3,7,11):
        d.text(x0+(i+.5)*step,y0-2.65,str(i+1),9.2,SUBTLE)
        d.text(x0-1.5,y0+(i+.5)*step,str(i+1),9.2,SUBTLE,ha='right')
    for j,(fill,label) in enumerate(((SEA,'86 active'),('white','58 removed'))):
        d.box(132.6,49.3+5.5*j,3.1,3.1,fill,GREY,.65)
        d.text(138,50.85+5.5*j,label,10.2,ha='left')
    return d.fig


def map_pair(d,fields,names,words,y,step,highlight,english=None):
    # A common query axis aligns both matrices without abbreviating tokens.
    n,m=fields[0].shape
    starts=[4.8,161.2-step*m]
    for j,(arr,x,name) in enumerate(zip(fields,starts,names)):
        d.panel(x-3.6,3.3,'ab'[j])
        d.text(x+step*m/2,3.4,name,11.3)
        d.matrix(x,y,n,m,step,colors=WARM(arr),grid='#b4b6b6',edge=GREY,
                 linewidth=.39,outer=.56)
        d.box(x-.17,y+step*highlight-.05,step*m+.34,step+.1,'none',GREEN,1.05,z=6)
        col=arr[highlight].argmax()
        d.box(x+step*col+.12,y+step*highlight+.12,step-.24,step-.24,
              'none',INK,.95,z=7)
        for i in range(m):
            if english:
                d.text(x+(i+.5)*step,y-1.25,english[i],9.7,rotation=62,ha='left',
                       rotation_mode='anchor')
            else:
                d.text(x+(i+.5)*step,y-2.93,str(i+1),9.3,SUBTLE)
    for i,w in enumerate(words):
        yy=y+(i+.5)*step
        color=GREEN if i==highlight else INK
        if english:
            d.text(83,yy,w,10.4,color)
        else:
            d.text(76,yy,str(i+1),9.6,SUBTLE,ha='right')
            d.text(79,yy,w,10.6,color,ha='left')
    qy=y+(highlight+.5)*step
    d.arrow((73,qy),(starts[0]+m*step+.3,qy),color=GREEN)
    d.arrow((93,qy),(starts[1]-.3,qy),color=GREEN)
    return starts


def sentiment_maps(data):
    d=Drawing(104)
    fields=[np.asarray(m['weights']) for m in data['maps']]
    names=[f"Layer {m['layer']}, head {m['head']}" for m in data['maps']]
    q=data['tokens'].index('but')
    dx=4.30
    starts=map_pair(d,fields,names,data['tokens'],12.6,dx,q)
    d.text(83,9.5,'Query',10.6)
    for j,(x,a) in enumerate(zip(starts,fields)):
        y=a[q]
        ax=d.axes(x,77.2,dx*len(y),16.7)
        ax.set(xlim=(.5,len(y)+.5),ylim=(0,.65),xticks=list(range(1,len(y)+1)),
               yticks=[0,.3,.6],yticklabels=['0','0.3','0.6'])
        ax.tick_params(axis='x',length=1.7,pad=1.5,labelsize=9.3)
        ax.tick_params(axis='y',length=1.65,pad=1.6,labelsize=9.2)
        if j==0: ax.yaxis.tick_right()
        ks=np.arange(1,len(y)+1)
        ax.vlines(ks,0,y,color=BROWN,lw=1)
        ax.scatter(ks,y,s=16,facecolors=CLAY,edgecolors=BROWN,lw=.58,zorder=5,clip_on=False)
        i=y.argmax()
        ax.annotate(f'{y[i]:.2f}',(i+1,y[i]),xytext=(i-2.5,y[i]+(-.07 if j==0 else .2)),
                    fontsize=9.8,ha='center',
                    arrowprops=dict(arrowstyle='-|>',mutation_scale=8,color=GREY,
                                    lw=.7,shrinkB=4,connectionstyle='arc3,rad=-.22'))
        d.text(x+7*dx,101.4,'Key position',10.5)
    d.text(83,83.7,'Weight\nfor but',10.2)
    d.weight_scale(73.1,94.5,19.8,'')
    d.text(83,91.7,'Map scale',9.5)
    return d.fig


def sentiment_outcomes(data):
    d=Drawing(76)
    d.panel(.25,3,'a')
    d.panel(85,3,'b')
    ax=d.axes(12.9,6.1,65.8,58.6)
    x=np.array(data['counts'])
    ax.set(xlim=(-3,130),ylim=(69,95),xticks=[0,29,58,86,115],yticks=[70,75,80,85,90,95],
           xlabel='Heads removed from BERT',ylabel='Accuracy (%)')
    guides(ax,x=58)
    for name,label,c,e,m in [('iterative','Iterative',SEA,GREEN,'o'),
                             ('static','Static',CLAY,BROWN,'s'),('random','Random',BLUE,NAVY,'^')]:
        a=data['curves'][name]
        if name=='random': ax.fill_between(x,a['low'],a['high'],fc='#e2eaef',ec='none',zorder=.2)
        series(ax,x,a['mean'],c,e,m,label,size=5,lw=1.7)
    legend(ax,'lower left')
    base=np.load(ROOT/'results/predictions/baseline.npz')
    masked=np.load(ROOT/'results/predictions/iterative_s13_k58.npz')
    np.testing.assert_array_equal(base['ids'],masked['ids'])
    np.testing.assert_array_equal(base['labels'],masked['labels'])
    x,y=[q['logits'][:,1]-q['logits'][:,0] for q in (base,masked)]
    ok=(x>0)==base['labels']
    after=(y>0)==base['labels']
    groups=(ok==after,ok & ~after,~ok & after)
    assert [g.sum() for g in groups]==[837,22,13]
    ax=d.axes(100.5,4.2,61,61)
    ticks=[-10,-5,0,5,10]
    ax.set(xlim=(-10.4,10.4),ylim=(-10.4,10.4),xticks=ticks,yticks=ticks,
           xlabel='Full model margin',ylabel='Margin after 58 removals')
    guides(ax,0,0)
    ax.plot([-10.4,10.4],[-10.4,10.4],color=BLUE,lw=.9,zorder=.5)
    for g,fill,edge,lab,sz in zip(groups,['#c4d1d9',CLAY,SEA],[NAVY,BROWN,GREEN],
                                 ['_nolegend_','New error','Repair'],[8,23,23]):
        ax.scatter(x[g],y[g],s=sz,fc=fill,ec=edge,lw=.37 if sz==8 else .65,label=lab,zorder=3)

    ax.legend(loc='upper left',frameon=False,handlelength=1.05,fontsize=9.6,
              labelspacing=.2,handletextpad=.4,borderaxespad=.32)
    for id_,s,t,rad in [(449,'A',(-7.5,2.35),.22),(171,'B',(3.5,-4.55),.2)]:
        i=int(np.flatnonzero(base['ids']==id_)[0])
        ax.annotate(s,(x[i],y[i]),xytext=t,ha='center',va='center',fontsize=11,
                    arrowprops=dict(arrowstyle='-|>',color=INK,lw=.75,shrinkB=3.7,
                                    mutation_scale=9,connectionstyle=f'arc3,rad={rad}'),zorder=5)
    return d.fig


ENGLISH=['A','man','in','an','orange','hat','star','ring','at','something','.','end']
GERMAN=['start','Ein','Mann','mit','einem','orangefarbenen','Hut','starrt','auf','etwas','.']


def released_shades():
    """Recover display levels only. Never use them for numerical model results."""
    with Image.open(ROOT/'team_study/nmt_attention_maps.png') as im:
        assert im.size==(2539,1950)
        original=np.asarray(im.convert('RGB'),dtype=float)
    # The archived plotting function uses Blues with fixed limits 0 and 1.
    palette=mpl.colormaps['Blues'](np.arange(256))[:,:3]*255
    rows=1414+((np.arange(11)+.5)*407/11).astype(int)
    for start in [171,804]:
        cols=start+((np.arange(12)+.5)*452/12).astype(int)
        rgb=original[rows[:,None],cols]
        for i in (-7,7):
            for j in (-7,7):
                np.testing.assert_array_equal(original[rows[:,None]+i,cols+j],rgb)
        distance=abs(rgb[:,:,None,:]-palette).max(-1)
        assert distance.min(-1).max()<1.01
        index=distance.argmin(axis=-1)
        # Maximum cells must remain unique under display rounding.
        assert (np.diff(np.sort(index)[:,-2:],axis=1)>3).all()
        yield index/255


def translation_maps(_):
    d=Drawing(139)
    fields=list(released_shades())
    map_pair(d,fields,['Layer 1, head 7','Layer 6, head 5'],GERMAN,25.1,4.93,2,ENGLISH)
    d.text(83,20.15,'German input',10.5)
    d.weight_scale(73.5,6.3,19,'')
    d.text(83,3.1,'Weight',10.2)
    assert [f[2].argmax() for f in fields]==[1,5]
    # The nearest palette index is only used for display. The lower drawing
    # uses solely the identity of the most strongly shaded cell per row.
    d.panel(.4,86.6,'c')
    en_x=[24,35.5,47,56.5,70.2,83.5,94,105.5,116,131.5,146,157]
    de_x=[24,35.5,48.5,60.7,73.4,95.1,114.5,127.5,138.2,149.7,160]
    for j,f in enumerate(fields):
        s=1 if j==0 else -1
        src_y, tgt_y = (91,105.6) if j==0 else (130.8,116.2)
        d.text(17,src_y-4.5*s,'Layer '+('1' if j==0 else '6'),10.2,ha='right')
        for x,word in zip(en_x,ENGLISH):
            d.text(x,src_y-s*4.5,word,10.1)
            d.dot(x,src_y,1.23,CLAY if j==0 else SEA,BROWN if j==0 else GREEN)
        for i,col in enumerate(f.argmax(axis=1)):
            u,v=en_x[col],de_x[i]
            angle=np.arctan2(tgt_y-src_y,v-u)
            vec=np.array([np.cos(angle),np.sin(angle)])
            d.arrow(np.array([u,src_y])+1.23*vec,np.array([v,tgt_y])-1.32*vec,
                    color=(BROWN if j==0 else GREEN) if i==2 else GREY,
                    lw=1.32 if i==2 else .6,length=1.67,width=1.04)
            d.dot(v,tgt_y,1.23,CLAY if i==2 and j==0 else (SEA if i==2 else 'white'),GREY)
    for x,w in zip(de_x,GERMAN):
        d.text(x,110.9,w,10.1, GREEN if w=='Mann' else INK)
    d.text(17,110.9,'Query',10.3,ha='right')
    return d.fig


def swarm(values,sep):
    """Pack markers horizontally. Vertical positions are the recorded BLEU changes."""
    x=np.zeros(len(values))
    done=[]
    for i in np.argsort(values,kind='stable'):
        neighbors=[j for j in done if abs(values[j]-values[i])<sep]
        dx=[np.sqrt(sep**2-(values[j]-values[i])**2) for j in neighbors]
        cand=[0]+[x[j]+s*t for j,t in zip(neighbors,dx) for s in (1,-1)]
        x[i]=next(c for c in sorted(cand,key=abs)
                  if all(abs(c-x[j])>=t-1e-6 for j,t in zip(neighbors,dx)))
        done.append(i)
    return x


def translation_outcomes(data):
    d=Drawing(74)
    d.panel(.3,3,'a')
    d.panel(82.7,3,'b')
    ax=d.axes(15.8,5.5,60.4,56.6)
    labels=['Encoder','Decoder','Cross']
    styles=[(SEA,GREEN,'o'),(BLUE,NAVY,'s'),(CLAY,BROWN,'^')]
    single=read('team_study/nmt_metrics_summary.json')['single_head_ablation']
    delta=np.array(single['delta_bleu']).reshape(3,48)
    ax.set(xlim=(-.5,2.5),ylim=(-1.25,.5),xticks=[0,1,2],xticklabels=labels,
           ylabel='Change in validation BLEU',yticks=[-1.2,-.8,-.4,0,.4],xlabel='Family of the removed head')
    guides(ax,y=0)
    for i,(v,(fc,ec,m)) in enumerate(zip(delta,styles)):
        offsets=swarm(v,.047)*56.6/1.75*3/60.4
        assert abs(offsets).max()<.48
        ax.scatter(i+offsets,v,s=12,c=fc,edgecolors=ec,marker=m,lw=.5,zorder=3)
        median=np.median(v)
        ax.plot([i-.37,i+.37],[median,median],lw=1.02,color=INK,zorder=4)
    ax=d.axes(96.8,5.5,66.5,56.6)
    ax.set(xlim=(-1.3,49.5),ylim=(-1,42),xticks=[0,12,24,36,48],yticks=[0,10,20,30,40],
           xlabel='Heads removed within one family',ylabel='Validation BLEU')
    guides(ax,x=24)
    for group,(c,e,m),name in zip(data['roles'],styles,['Encoder self','Decoder self','Cross']):
        series(ax,group['removed'],group['bleu'],c,e,m,name)
    legend(ax,'lower left')
    return d.fig


def alternative_score(data):
    d=Drawing(74)
    d.panel(.3,3,'a')
    d.panel(85,3,'b')
    ax=d.axes(14.6,5.1,64,56.5)
    curves=read('results/calibration_analysis.json')['cumulative_contribution']
    ax.set(xlim=(0,128),ylim=(0,103),xticks=[0,32,64,96,128],yticks=[0,25,50,75,100],
           xlabel='Examples included, largest first',ylabel='Cumulative share (%)')
    guides(ax,x=5)
    for method,c,e,label in [('taylor',CLAY,BROWN,'Loss'),('margin',SEA,GREEN,'Margin')]:
        values=np.asarray(curves[method])*100
        x=np.arange(values.shape[1])
        y=values.mean(axis=0)
        ax.plot(x,y,lw=2.1,color=c,label=label)
        ax.scatter([5],[y[5]],s=32,c=c,edgecolors=e,lw=.68,zorder=5)
        tx,ty=(23,80) if method=='taylor' else (34,6)
        ax.annotate(f'{y[5]:.1f}%',(5,y[5]),xytext=(tx,ty),fontsize=10.2,
                    arrowprops=dict(arrowstyle='-|>',mutation_scale=8,color=GREY,
                                    lw=.7,shrinkB=4,connectionstyle='arc3,rad=-.26'))
    legend(ax,'lower right')
    ax=d.axes(109.5,5.1,54,56.5)
    effects=read('results/analysis.json')['margin_vs_static']
    ax.set(xlim=(-1.3,4.75),ylim=(-.7,8.7),xticks=[-1,0,1,2,3,4],
           yticks=[8,7,6,5,3,2,1,0],yticklabels=['13','37','73','Mean']*2,
           xlabel='Accuracy gain (percentage points)')
    guides(ax,x=0)
    ax.axhline(4,color=SILVER,lw=.55)
    for row,y in zip(data['margin'],(8,3)):
        d.text(91.5,5.1+56.5*(8.7-y+1.5)/9.4,str(row['pruned'])+'\nheads',10.1)
        samples=sorted((e for e in effects if e['pruned']==row['pruned']),key=lambda e:e['seed'])
        assert [e['seed'] for e in samples]==[13,37,73]
        for j,v in enumerate(samples+[row]):
            mean=j==3
            lo,hi,point=[v[k] for k in ('ci_low_pp','ci_high_pp','gain_pp')]
            ax.errorbar(point,y-j,xerr=[[point-lo],[hi-point]],fmt='D' if mean else 'o',
                        color=GREEN if mean else NAVY,ecolor=GREEN if mean else NAVY,
                        ms=6 if mean else 5.2,mec=GREEN if mean else NAVY,mew=.79,
                        mfc=SEA if mean else BLUE,capsize=2.5,lw=1.3 if mean else .75)
    return d.fig
