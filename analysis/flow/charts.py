from common import *
import os
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.lib.colors import HexColor
from pypdf import PdfReader,PdfWriter,Transformation
fd=Path(os.environ.get('TTF_DIR','/Library/Frameworks/Python.framework/Versions/3.14/lib/python3.14/site-packages/matplotlib/mpl-data/fonts/ttf'))
for nm,s in [('R',''),('B','-Bold')]:
    fonts.registerFont(TTFont(nm,str(fd/f'DejaVuSans{s}.ttf')))
navy='#112D44';ink='#253E53';muted='#4A6273';soft='#DCE5EA';teal='#007A78';red='#B34022';blue='#265D96';pale='#EFF5F6'
def new(path,w,h):
    global c,H,W
    W,H=w,h
    c=Canvas(str(path),pagesize=(w,h))
    c.setTitle('Event-based optical flow | MVSEC dt1');c.setAuthor('Tetsuya Umetsu')
def txt(x,y,s,z=14,col=ink,b=False,a='left',lim=None):
    f='B' if b else 'R'
    tw=fonts.stringWidth(s,f,z)
    if lim and tw>lim:print('wide',round(tw),lim,s)
    if a=='right':x-=tw
    if a=='center':x-=tw/2
    if x<-.1 or x+tw>W+.1:print('page edge',s,x,x+tw)
    c.setFillColor(HexColor(col));c.setFont(f,z);c.drawString(x,H-y,s)
def line(x1,y1,x2,y2,cx=soft,w=1):
    c.setStrokeColor(HexColor(cx));c.setLineWidth(w);c.line(x1,H-y1,x2,H-y2)
def bar(x,y,v,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,v,h,fill=1,stroke=0)
def dot(x,y,r,col):
    c.setFillColor(HexColor(col));c.circle(x,H-y,r,stroke=0,fill=1)
def heading(n,title,sub):
    txt(1,20,f'Fig. {n}',14,teal,True)
    txt(63,20,title,17,navy,True,lim=W-64)
    txt(1,44,sub,13,muted,lim=W)
def chart1():
    new(figdir/'01-representations.pdf',442,274)
    heading(1,'Event representations','EV-FlowNet mean AEE (px). Lower is better.')
    x0=114
    for i in range(5):
        v=i*.25;x=x0+v*264
        line(x,64,x,213,'#EBEFF1')
        txt(x,232,f'{v:g}',11.5,muted,a='center')
    for j,(s,v,color) in enumerate(zip(['Voxel (5 bins)','Multi-τ','Single 20 ms'],fm[[0,4,2]],[navy,teal,blue])):
        y=77+j*51
        txt(103,y+16,s,13,ink,a='right')
        bar(x0,y,v*264,22,color)
        txt(x0+v*264+8,y+16,f'{v:.3f}',14,color,True)
    txt(1,264,'Multi-τ reduced error by 7.8% versus the best single τ.',13.5,ink,lim=W)
    c.save()
def chart2():
    new(figdir/'02-decay.pdf',510,274)
    heading(2,'Single-τ decay times','EV-FlowNet AEE (px) by sequence. Darker cells have lower error.')
    mat=ff[1:4];mat=np.column_stack([mat,mat.mean(1)])
    cw=85
    for j,s in enumerate(['Indoor 1','Indoor 2','Indoor 3','Outdoor 1','Mean']):
        txt(77+cw*j+cw/2,80,s,12,ink,True,'center')
    for i,t in enumerate([5,20,80]):
        y=91+i*46
        txt(62,y+26,f'{t} ms',13,ink,True,'right')
        for j,v in enumerate(mat[i]):
            p=np.clip((v-.6)/.72,0,1)
            clr='#'+''.join('%02x'%round(a*(1-p)+b*p) for a,b in zip([8,100,103],[238,245,247]))
            bar(77+j*cw,y,cw-3,43,clr)
            txt(77+j*cw+(cw-3)/2,y+27,f'{v:.3f}',14,'#ffffff' if p<.286 else navy,j==4 or v==min(mat[:,j]),'center')
    txt(1,264,'20 ms had the lowest error indoors. Outdoors, 5 ms led.',13.5,ink,lim=W)
    c.save()
def chart3():
    new(figdir/'03-architecture.pdf',974,282)
    heading(3,'Feedforward EV-FlowNet and recurrent ConvGRU','Mean AEE (px) across the four sequences. Lower is better.')
    for x,label,color in [(650,'EV-FlowNet',blue),(817,'ConvGRU',teal)]:
        dot(x,39,5,color);txt(x+12,44,label,13,color,True)
    x0=62;z=161
    for v in [0,.3,.6,.9,1.2]:
        y=251-v*z
        line(x0,y,958,y,w=.85);txt(x0-10,y+4,f'{v:g}',12,muted,a='right')
    for j,name in enumerate(['Voxel','Single 5 ms','Single 20 ms','Single 80 ms','Multi-τ']):
        x=x0+89+j*179
        for shift,v,color in [(-30,fm[j],blue),(30,gm[j],teal)]:
            bar(x+shift-26,251-v*z,52,v*z,color)
            txt(x+shift,244-v*z,f'{v:.3f}',13.5,color,True,'center')
        txt(x,274,name,13.5,ink,True,'center')
    c.save()
def chart4():
    new(figdir/'04-affine.pdf',974,186)
    heading(4,'Dense flow and a single global affine field','Mean AEE (px) with the same input and feedforward backbone.')
    for x,label,color in [(650,'Dense flow',blue),(817,'Affine (K = 1)',red)]:
        dot(x,39,5,color);txt(x+12,44,label,13,color,True)
    x0=167;scale=407
    for v in [0,.25,.5,.75,1,1.25,1.5,1.75]:
        x=x0+v*scale;line(x,62,x,161);txt(x,180,f'{v:g}',11.5,muted,a='center')
    for j,n in enumerate(['Voxel','Single 5 ms']):
        y=64+53*j
        txt(143,y+24,n,14,navy,True,'right')
        for yy,v,color in [(y,fm[j],blue),(y+21,am[j],red)]:
            bar(x0,yy,v*scale,17,color)
            txt(x0+v*scale+7,yy+13,f'{v:.3f}',13.5,color,True)
    c.save()
for fn in [chart1,chart2,chart3,chart4]:fn()
pagew,pageh=1080,764
new(root/'base.pdf',pagew,pageh)
def header(num,title):
    txt(52,37,'EPFL    /    Laboratory of Intelligent Systems',13,teal,True)
    txt(1026,37,'Tetsuya Umetsu    /    23 December 2026',13,muted,a='right')
    txt(51,86,title,30,navy,True,lim=975)
    line(52,718,1026,718)
    txt(52,743,'MVSEC dt1     /     Indoor Flying 1, 2 and 3, Outdoor Day 1     /     Seed 0',12.5,muted)
    txt(1026,743,f'{num}   /   3',12.5,navy,True,'right')
header(1,'Event-based optical flow')
txt(52,118,'We report average endpoint error (AEE) in pixels, giving each of the four sequences equal weight.',16,muted)
for i,s in enumerate(bullets):
    y=163+i*32
    dot(59,y-5,3.3,teal);txt(75,y,s,15.8,ink,lim=945)
txt(52,330,'Planned addition',14,teal,True)
txt(205,330,'Hebbian augmentation and its effect on flow accuracy.',14.5,ink)
line(52,353,1026,353)
txt(52,672,'Training protocol',13.5,teal,True)
txt(201,672,'UZH-FPV, 1,000 events per input, 200 epochs. We selected the checkpoint with the lowest training loss.',13.2,ink,lim=825)
txt(52,696,'All models predict displacement. Each time surface resets at the start of the window. Multi-τ uses 5, 20 and 80 ms.',13.2,muted,lim=973)
c.showPage()
header(2,'Architecture and motion model')
txt(52,118,'ConvGRU reduced error most at 80 ms, from 1.024 to 0.801 px. Voxel input favored the feedforward model.',15.5,muted,lim=970)
txt(52,453,'EV-FlowNet used a learning rate of 0.0002 and ConvGRU used 0.00005. Both architecture and learning rate varied.',13.4,muted,lim=978)
line(52,471,1026,471)
txt(52,696,'The affine model had higher error on all four sequences for both inputs.',15,ink,True)
c.showPage()
header(3,'All three models underestimated motion in this window')
txt(52,119,'Fig. 5',14,teal,True)
txt(114,119,'Indoor Flying 1, 31.5326 to 31.5645 s. The same 6,512 events produced each prediction.',15,ink)
txt(52,687,'The arrows show 121 matched locations. The medians and error maps use all 5,548 valid event pixels.',13.8,ink,lim=975)
txt(52,706,'The lower row shows the input events and the three prediction errors. This example covers one interval.',13.2,muted)
c.showPage()
c.save()
doc=PdfReader(str(root/'base.pdf'))
writer=PdfWriter()
for i,p in enumerate(doc.pages):
    for key,x,y,w in [[('01-representations',52,369,442),('02-decay',517,369,510)],[('03-architecture',52,137,974),('04-affine',52,487,974)],[('05-flow',73,134,934)]][i]:
        chart=PdfReader(str(figdir/(key+'.pdf'))).pages[0]
        scale=w/float(chart.mediabox.width)
        height=scale*float(chart.mediabox.height)
        print(key,'height',height,'end',y+height)
        p.merge_transformed_page(chart,Transformation().scale(scale).translate(x,pageh-y-height))
    writer.add_page(p)
writer.add_metadata({'/Title':'Event-based optical flow | MVSEC results','/Author':'Tetsuya Umetsu'})
writer.write(str(root/'LIS-Meeting-23-Dec.pdf'))

