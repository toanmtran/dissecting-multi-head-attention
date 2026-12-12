"""Worked attention calculation, parallel paths and translation architecture."""
import numpy as np
from report_art import (Drawing, WARM, SEA, GREEN, CLAY, BROWN,
                        BLUE, NAVY, INK, GREY, SILVER, PAPER)


def example():
    scores = np.array([[0,0,1],[0,0,0],[1,0,0]])*np.log(2)
    values = np.array([[2.,0.],[0.,2.],[1.,2.]])
    a = np.exp(scores)
    a /= a.sum(axis=1, keepdims=True)
    z = a @ values
    np.testing.assert_allclose(z[-1], [1.25,1])
    return a, values, z


def one_head(_):
    d = Drawing(88)
    a, v, z = example()
    words = ('not','very','good')
    d.panel(.3,3,'a')
    t = 12
    # All rows of the worked example. Darker cells in the central matrix
    # have larger weights. The green rectangle follows one output token.
    for x, dx, name in [(16,10,'Scaled scores'),(63,10,'Attention weights'),
                        (105,10,'Values'),(137,12,'Outputs')]:
        d.text(x+(1.5 if x<100 else 1)*dx,3,name,11.2)
        if x < 100:
            for i,w in enumerate(words):
                d.text(x+(i+.5)*dx,8.7,w,10)
        else:
            for i in range(2):
                d.text(x+(i+.5)*dx,8.7,str(i+1),10)
    for i,w in enumerate(words):
        d.text(14, t+3.65+7.3*i,w,10.4,ha='right')
    e = r'$\ln 2$'
    d.matrix(16,t,3,3,10,7.3,labels=[[0,0,e],[0,0,0],[e,0,0]],grid=GREY,linewidth=.48)
    d.arrow((47.4,23),(61.5,23))
    d.text(54.5,19.8,'Softmax',9.8)
    d.matrix(63,t,3,3,10,7.3,colors=WARM(a),
             labels=[['1/4','1/4','1/2'],['1/3']*3,['1/2','1/4','1/4']],
             grid=GREY,linewidth=.48)
    d.text(99,22.95,r'$\times$',15)
    d.matrix(105,t,3,2,10,7.3,labels=v.astype(int),grid=GREY,linewidth=.48)
    d.text(131,22.95,'$=$',15)
    d.matrix(137,t,3,2,12,7.3,labels=[['1','1.5'],['1','4/3'],['1.25','1']],grid=GREY,linewidth=.48)
    for x,w in [(16,30),(63,30),(137,24)]:
        d.box(x-.22,26.5,w+.44,7.65,'none',GREEN,1.33,z=6)
    # Each pair of nodes contains the two coordinates of one token.
    d.panel(.3,41,'b')
    d.text(14.4,41,'Values',10.8)
    d.text(41,41,'Outputs',10.8)
    py = lambda i,k: 48.7+i*14.9+k*5.7
    for i in range(3):
        for j in range(3):
            for k in range(2):
                d.arrow((16.8,py(j,k)),(38.65,py(i,k)),lw=.72,
                        color=WARM(a[i,j]*1.93),width=1.0,length=1.57)
    for i,s in enumerate(words):
        d.text(10.5,py(i,0)+2.85,s,10,ha='right')
        for k in range(2):
            y=py(i,k)
            d.dot(14.4,y,2.35)
            d.text(14.4,y,int(v[i,k]),9.6)
            d.dot(41,y,2.35,SEA if i==2 else 'white')
            d.text(45,y,[['1','1.5'],['1','4/3'],['1.25','1']][i][k],9.6,ha='left')
    # Equivalent linear operation on the six stacked value components.
    d.panel(56,41,'c')
    d.text(88.3,41,'Value coordinates',10.7)
    d.text(59.6,68.4,'Output coordinates',10.2,rotation=90)
    x0,y0,step,r = 70.3,50,12.56,5.83
    for i,w in enumerate(words):
        d.text(x0+i*step+r,46.7,w,9.8)
        d.text(x0-1.8,y0+i*step+r,w,9.8,ha='right')
        for j in range(3):
            d.matrix(x0+j*step,y0+i*step,2,2,r,colors=WARM(a[i,j]*np.eye(2)),
                     edge='#9ca3a4',grid=SILVER,linewidth=.5,outer=.5)
    d.box(x0-.4,y0+2*step-.4,2*step+2*r+.8,2*r+.8,'none',GREEN,1.05,z=6)
    # Geometry of the weighted sum in the last row.
    d.panel(111,41,'d')
    ax=d.axes(123,40.1,41.2,38.5)
    ax.set(xlim=(-.23,2.24),ylim=(-.23,2.3),xticks=[0,1,2],yticks=[0,1,2],
           xlabel='First coordinate',ylabel='Second coordinate')
    ax.fill(v[:,0],v[:,1],fc='#e4f5f3',ec=GREEN,lw=.95)
    ax.plot([0,1.25,1.25],[1,1,0],ls='--',color=GREY,lw=.85)
    ax.plot([.5,2],[2,0],color=GREEN,lw=1.12)
    ax.scatter(*v.T,s=32,facecolors=SEA,edgecolors=GREEN,lw=.72,zorder=4)
    ax.scatter(*z[-1],s=37,color=CLAY,edgecolors=BROWN,lw=.76,zorder=5)
    for (x,y), s in zip([(-.04,1.47),(1.19,2),(1.36,.07)], ['very','good','not']):
        ax.text(x,y,s,fontsize=9.8,va='center')
    ax.annotate('Output',z[-1],xytext=(1.48,1.44),fontsize=9.6,
                arrowprops=dict(arrowstyle='-|>',mutation_scale=8,
                lw=.69,color=GREY,shrinkB=4,connectionstyle='arc3,rad=.25'))
    return d.fig


def parallel_heads(_):
    d=Drawing(101)
    a, _, _=example()
    # Second head visits the same keys with a different query and key map.
    weights=(a, a[[2,0,1]][:,[0,2,1]])
    # The residual and summed terms have identical widths.
    d.matrix(1,47.1,3,4,2.7)
    d.text(6.4,58.8,'Input',10.7)
    d.text(6.4,43.8,'$X$',11.6)
    d.line((11.8,51.15),(16,51.15),(16,2.3),(147.7,2.3))
    d.arrow((147.7,2.3),(147.7,48.1))
    d.box(61,0,41,5,'white','none',0,z=3.3)
    d.text(81.5,2.4,'Residual connection',10.7)
    d.line((16,51.15),(16,76))
    d.dot(16,51.15,.51,INK)
    for k,(y,shade,outline) in enumerate(((6.8,SEA,GREEN),(55.2,CLAY,BROWN))):
        d.box(20,y,103,44.8,shade,outline,.78,r=4,z=.5)
        d.text(120,y+4.1,f'Head {k+1}',11,ha='right')
        yc=y+20.8
        d.line((24,y+6.5),(24,y+35.1))
        d.line((16,yc),(24,yc))
        d.dot(24,yc,.42,INK)
        for name,yy in zip(['Queries','Keys','Values'],[y+6.5,yc,y+35.1]):
            d.arrow((24,yy),(32,yy))
            d.matrix(32.4,yy-3.6,3,2,2.4)
            d.text(34.8,yy+6.55,name,10.2)
        d.line((37.2,y+6.5),(45.5,y+6.5),(45.5,yc),(37.2,yc))
        d.arrow((45.5,y+13.65),(53.8,y+13.65))
        d.matrix(54.2,y+9.15,3,3,3,colors=WARM(weights[k]),linewidth=.55)
        d.text(58.7,y+21.1,'Weights',10.5)
        d.line((63.2,y+13.65),(72.4,y+13.65),(72.4,y+35.1),(37.2,y+35.1))
        d.arrow((72.4,y+24.38),(79.2,y+24.38))
        d.matrix(79.6,y+20.78,3,2,2.4)
        d.text(82,y+31.05,'Mixture',10.35)
        d.arrow((84.4,y+24.38),(105.9,y+24.38))
        d.text(95.3,y+21.4,'Project',10.4)
        d.matrix(106.3,y+20.78,3,4,2.4)
        d.text(111.1,y+31.05,'Contribution',10.2)
        d.line((115.9,y+24.38),(128.1,y+24.38))
        d.dot(128.1,y+24.38,.74)
        d.dot(136.6,y+24.38,.74)
        d.line((128.1,y+24.38),(136.6,y+24.38-4.9*k),lw=1.05)
        d.text(132.3,y+28.8,'Gate on' if k==0 else 'Gate off',10.2)
        d.line((136.6,y+24.38),(141.8,y+24.38),(141.8,50.6))
    d.arrow((141.8,50.6),(145.1,50.6),length=1.6)
    d.plus(147.7,50.6,2.15)
    d.arrow((149.85,50.6),(153.35,50.6),length=1.6)
    d.matrix(153.8,46.55,3,4,2.7)
    d.text(159.2,58.6,'Sum',10.7)
    return d.fig


def access_routes(_):
    d=Drawing(95)
    def token_vectors(tokens,y):
        d.box(15.3,y-12.7,14,25.4,'white',GREY,.73,2.1,ls=(0,(2.5,1.4)))
        d.line((31,y-8.5),(31,y+8.5))
        for w,yy in zip(tokens,[y-8.5,y,y+8.5]):
            d.text(10,yy,w,10.5,ha='right')
            d.arrow((11,yy),(16.7,yy))
            d.matrix(17.15,yy-1.29,1,4,2.58)
            d.line((27.47,yy),(31,yy))
        d.arrow((31,y),(36.3,y))
        d.text(22.3,y-16.9,'Token vectors',10.2)

    def norm(x,y):
        d.box(x-1.6,y-10.9,3.2,21.8,SEA,GREEN,.8,1.2)

    def sublayer(x,y,operation):
        is_ff=operation=='ff'
        is_cross=operation=='cross'
        end=x+(22 if is_ff else 28)
        norm(x,y)
        # The bypass and the learned branch both feed the addition.
        d.arrow((x-3.8,y),(x-3.8,y-13),(end,y-13),(end,y-2.08))
        d.plus(end,y,1.84,PAPER)
        if is_ff:
            d.line((x+1.6,y),(x+5.5,y))
            for xx in [x+5.5,x+17.7]:
                d.line((xx,y-8.5),(xx,y+8.5))
            for yy in (y-8.5,y,y+8.5):
                d.arrow((x+5.5,yy),(x+8.16,yy),length=1.37)
                d.box(x+8.4,yy-1.43,6.4,2.86,BLUE,NAVY,.82,1.22)
                d.line((x+14.8,yy),(x+17.7,yy))
            d.arrow((x+17.7,y),(end-1.9,y),length=1.3)
        else:
            d.arrow((x+1.6,y),(x+5.5,y))
            d.box(x+5.9,y-10.9,16.5,21.8,CLAY,BROWN,.83,1.8)
            if is_cross:
                # English values enter from above. German queries come from the left.
                for yy in (y-5.9,y+1.35,y+8.6):
                    d.line((x+6.6,yy),(x+21.45,yy),color=BROWN,lw=.7,ls=(0,(2,1.2)))
                    d.dot(x+6.6,yy,.56,'white',BROWN,.6)
                    for xx in [x+7.5,x+12.15,x+16.8]:
                        d.line((xx,y-10.9),(x+21.45,yy),color=BROWN,lw=.74)
                    d.dot(x+21.45,yy,.56,'white',BROWN,.6)
                for xx in [x+7.5,x+12.15,x+16.8]:
                    d.dot(xx,y-10.9,.58,'white',BROWN,.65)
            else:
                for i,yy in enumerate((y-8.5,y,y+8.5)):
                    for j,zz in enumerate((y-8.5,y,y+8.5)):
                        if operation=='causal' and j>i: continue
                        d.line((x+6.72,zz),(x+21.62,yy),color=BROWN,lw=.84)
                    for xx in (x+6.72,x+21.62):
                        d.dot(xx,yy,.56,'white',BROWN,.64)
            d.arrow((x+22.4,y),(end-1.94,y),length=1.68)
        d.arrow((end+1.84,y),(end+6.28,y))

    for k, (y,tokens) in enumerate(((24,['I','see','it']),(73,['start','Ich','sehe']))):
        d.panel(.25,y-20,'ab'[k])
        token_vectors(tokens,y)
        d.box(32.5,y-15, (103 if k else 67), 28,PAPER,GREY,.78,2.2,.5,(0,(2.6,1.45)))
        sublayer(38,y,'causal' if k else 'full')
        if k:
            sublayer(74,y,'cross')
        sublayer(74+36*k,y,'ff')
        d.text(51,y+16.7,'Masked self-attention' if k else 'Self-attention',10.35)
        d.text(84.6+36*k,y+16.7,'Feed-forward',10.35)
        d.text(59,y-18.6,('Decoder' if k else 'Encoder')+' layer',11)
        d.text(95+36*k,y-18.6,r'$\times\,6$',11.6)
        norm(104+36*k,y)
    d.text(88.5,89.7,'Cross-attention',10.35)
    d.arrow((105.6,24),(120.4,24))
    d.matrix(120.8,19.35,3,4,3.1)
    d.text(127,14.9,'Encoded English',10.7)
    d.box(87.5,56.7,1.3,5.1,PAPER,'none',0,z=3.05)
    d.arrow((127,28.65),(127,46.1),(88.15,46.1),(88.15,61.38),z=4)
    d.text(112.8,42.8,'Keys and values',10.4)
    d.line((141.6,73),(144.7,73))
    d.line((144.7,64.5),(144.7,81.5))
    d.text(153,54.3,'Next token',10.6)
    for yy, word in zip([64.5,73,81.5],['Ich','sehe','es']):
        d.arrow((144.7,yy),(147.6,yy),length=1.48)
        d.box(148,yy-1.9,5.8,3.8,SEA,GREEN,.83,1.4)
        d.arrow((153.8,yy),(157.6,yy),length=1.58)
        d.text(158.2,yy,word,10.5,ha='left')
    return d.fig
