"""A printable, complete atlas of measured BERT attention, one page per layer."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib import colors, cm
from report_art import style, WARM, INK, GREY, GREEN

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"report/figures/A1_all_attention_heads.pdf"

def generate():
    style()
    tokens=json.loads((ROOT/"results/illustration_attention.json").read_text(encoding="utf-8"))["tokens"]
    with np.load(ROOT/"results/illustration_attention.npz") as archive:
        attention=archive["attention"]
    layers,heads,n,k=attention.shape
    assert (layers,heads)==(12,12) and n==k==len(tokens)
    np.testing.assert_allclose(attention.sum(-1),1.,atol=3e-6)
    q=tokens.index("but")
    with PdfPages(DEST,metadata={"Title":"BERT attention on a fixed sentence, all 144 heads"}) as pdf:
        for layer,fields in enumerate(attention,1):
            fig=plt.figure(figsize=(297/25.4,210/25.4))
            def label(x,y,s,size=10.5,**kwargs):
                return fig.text(x/297,1-y/210,s,fontsize=size,va="center",**kwargs)
            label(15,9,f"BERT self-attention   ·   Layer {layer} of 12",16,color=INK)
            label(15,18,"Rows are queries and columns are keys. The outline follows query 8, “but”, in every head.",11,color=GREY)
            label(226,7,"Attention weight",10.5,color=GREY)
            cax=fig.add_axes([226/297,1-13/210,48/297,2.5/210])
            cb=fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(0,1),cmap=WARM),cax=cax,
                            orientation="horizontal",ticks=[0,.5,1])
            cb.solids.set_rasterized(False)
            cb.solids.set_edgecolor('face')
            cb.outline.set_linewidth(.5)
            cb.ax.tick_params(length=2,labelsize=10,pad=2)
            for h,field in enumerate(fields):
                x=25+(h%4)*70;y=32+(h//4)*52;side=38
                label(x,y-3.2,f"Head {h+1}",11,color=INK)
                ax=fig.add_axes([x/297,1-(y+side)/210,side/297,side/210])
                ax.pcolormesh(np.arange(n+1)-.5, np.arange(n+1)-.5, field, cmap=WARM,
                              vmin=0, vmax=1, edgecolors="#bcbcbc", linewidth=.26)
                ax.invert_yaxis()
                ax.set_xticks([0,q,n-1],["1",str(q+1),str(n)],fontsize=10)
                ax.set_yticks([0,q,n-1],["1",str(q+1),str(n)],fontsize=10)
                ax.tick_params(length=0,pad=1)
                for spine in ax.spines.values():spine.set_linewidth(.5)
                ax.add_patch(Rectangle((-.49,q-.49),n-.02,.98,fill=False,ec=GREEN,lw=.8))
            label(15,187,"Token position",11,color=INK)
            for i,w in enumerate(tokens):
                x=16+(i%7)*40
                label(x,194+(i//7)*7,f"{i+1}   {w}",10.5,color=INK)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Wrote the 12-layer BERT atlas to {DEST}")

if __name__=="__main__":
    generate()
