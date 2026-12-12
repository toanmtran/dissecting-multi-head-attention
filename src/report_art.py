"""Typeset the report's diagrams at their final printed size, in millimetres."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK, GREY, SUBTLE = '#0c0c0d', '#424b4f', '#61696c'
SEA, GREEN = '#a0d9d3', '#317f79'
CLAY, BROWN = '#d18362', '#793e28'
BLUE, NAVY = '#aec3cf', '#46697c'
PAPER, SILVER = '#c6cecf', '#c4c4c4'
WARM = LinearSegmentedColormap.from_list('weight', [
    (0, '#ffffff'), (.065, '#ffeed7'), (.16, '#ffdabe'), (.28, '#eca781'),
    (.43, '#d18362'), (.6, '#a15b43'), (.8, '#6e3328'), (1, '#3b1411')], 256)
W = 166


def style():
    for f in (ROOT / 'src/fonts').glob('*.ttf'):
        font_manager.fontManager.addfont(str(f))
    mpl.rcParams.update({
        'font.family': 'Source Sans 3', 'font.size': 10.7, 'text.color': INK,
        'axes.labelsize': 10.6, 'axes.labelcolor': INK, 'axes.linewidth': .83,
        'axes.edgecolor': INK, 'xtick.color': SUBTLE, 'ytick.color': SUBTLE,
        'xtick.labelsize': 9.6, 'ytick.labelsize': 9.6,
        'axes.unicode_minus': True, 'mathtext.fontset': 'cm',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
        'lines.solid_capstyle': 'round', 'lines.solid_joinstyle': 'round',
        'path.simplify': False
    })


def head(ax, a, b, length=1.75, width=1.05, color=INK, z=3):
    a, b = np.array(a), np.array(b)
    u = (b-a) / np.linalg.norm(b-a)
    v = np.array([-u[1], u[0]]) * width / 2
    end = b-u*length
    ax.add_patch(Polygon([b, end+v, end-v], closed=True, facecolor=color,
                         edgecolor='none', zorder=z))
    return b - u*length*.68


class Drawing:
    def __init__(self, h, w=W):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w/25.4, h/25.4))
        self.base = self.fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
        self.base.set_axis_off()

    def axes(self, x, y, w, h):
        a = self.fig.add_axes([x/self.w, 1-(y+h)/self.h, w/self.w, h/self.h])
        a.tick_params(which='major', length=2.6, pad=2.1, color=INK, width=.67)
        a.tick_params(which='minor', length=1.5, color=INK, width=.55)
        a.xaxis.labelpad, a.yaxis.labelpad = 2, 2
        return a

    def text(self, x, y, s, size=10.7, color=INK, ha='center', **kw):
        self.base.text(x, y, s, ha=ha, va='center', fontsize=size, color=color,
                       zorder=8, linespacing=1.03, **kw)

    def panel(self, x, y, letter):
        self.text(x, y, letter + ')', 12.6, ha='left')

    def box(self, x, y, w, h, fill='white', edge=INK, lw=.72, r=0, z=2, ls='-'):
        args = dict(fc=fill, ec=edge, lw=lw, zorder=z, linestyle=ls)
        patch = (FancyBboxPatch((x,y), w,h, boxstyle=f'round,pad=0,rounding_size={r}', **args)
                 if r else Rectangle((x,y),w,h,**args))
        self.base.add_patch(patch)

    def dot(self, x, y, r, fill='white', edge=INK, lw=.69, z=5):
        self.base.add_patch(Circle((x,y), r, facecolor=fill, edgecolor=edge,
                                   lw=lw, zorder=z))

    def line(self, *points, color=INK, lw=.72, z=3, ls='-'):
        self.base.plot(*np.array(points).T, color=color, lw=lw, zorder=z, ls=ls,
                       solid_capstyle='butt', solid_joinstyle='miter')

    def arrow(self, *points, color=INK, lw=.72, z=3, length=1.86, width=1.07):
        a = head(self.base, *points[-2:], length, width, color, z)
        self.line(*points[:-1], a, color=color, lw=lw, z=z)

    def curve(self, a, b, c, color=GREY, lw=.68):
        end = head(self.base, b, c, 1.94, 1.25, color)
        path = MplPath([a,b,end], [MplPath.MOVETO,MplPath.CURVE3,MplPath.CURVE3])
        self.base.add_patch(PathPatch(path, fc='none', ec=color, lw=lw, zorder=4))

    def plus(self, x, y, r=1.85, fill='white'):
        self.dot(x,y,r,fill)
        self.line((x-r,y),(x+r,y),z=6,lw=.6)
        self.line((x,y-r),(x,y+r),z=6,lw=.6)

    def matrix(self, x, y, rows, cols, dx, dy=None, colors=None, labels=None,
               edge=INK, grid=INK, linewidth=.6, size=10.2, outer=.7):
        """Draw at upper left. Shared edges are stroked once, including in PDF."""
        dy = dx if dy is None else dy
        self.box(x,y,dx*cols,dy*rows,edge='none',z=3.5)
        for i in range(rows):
            for j in range(cols):
                if colors is not None:
                    self.box(x+j*dx,y+i*dy,dx,dy,colors[i][j],'none',0,z=4)
                if labels is not None:
                    self.text(x+(j+.5)*dx,y+(i+.5)*dy,labels[i][j],size)
        for i in range(1,rows):
            self.line((x,y+i*dy),(x+cols*dx,y+i*dy),lw=linewidth,color=grid,z=5)
        for j in range(1,cols):
            self.line((x+j*dx,y),(x+j*dx,y+rows*dy),lw=linewidth,color=grid,z=5)
        self.box(x,y,dx*cols,dy*rows,'none',edge,outer,z=5)

    def weight_scale(self, x, y, w, title='Weight'):
        self.text(x-2,y+1.42,title,10.3,ha='right')
        for j in range(256):
            self.box(x+w*j/256,y,min(w/256+.28,w*(1-j/256)),2.8,WARM(j),'none',0)
        self.box(x,y,w,2.8,'none',GREY,.5,z=4)
        for t,s in [(0,'0'),(.5,'0.5'),(1,'1')]:
            self.line((x+t*w,y+2.8),(x+t*w,y+3.8),color=GREY,lw=.58)
            self.text(x+t*w,y+5.7,s,9.3,SUBTLE)


def guides(ax, x=None, y=None):
    if x is not None:
        ax.axvline(x, color=GREY, lw=.88, dashes=(3,1.8), zorder=1)
    if y is not None:
        ax.axhline(y, color=GREY, lw=.88, dashes=(3,1.8), zorder=1)


def legend(ax, loc='best', **kw):
    ax.legend(loc=loc, fontsize=9.5, handlelength=1.8, handletextpad=.55,
              labelspacing=.28, frameon=False, borderaxespad=.35, **kw)


def series(ax, x, y, shade, outline, marker, name, lw=1.9, size=5.4, **kw):
    ax.plot(x,y,marker=marker,ms=size,lw=lw,color=shade,markeredgecolor=outline,
            markeredgewidth=.65,markerfacecolor=shade,label=name,**kw)
