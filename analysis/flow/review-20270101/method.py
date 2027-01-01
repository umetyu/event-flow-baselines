from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
for fn,s in [('R','Arial'),('B','Arial Bold')]:
 pdfmetrics.registerFont(TTFont(fn,'/System/Library/Fonts/Supplemental/'+s+'.ttf'))
c=Canvas('method.pdf',pagesize=(514,87))
navy='#17334b';green='#00796f';pale='#e3f3ef'
def txt(x,y,s,f='R',sz=9,col=navy):
 c.setFont(f,sz); c.setFillColor(HexColor(col)); c.drawCentredString(x,y,s)
def line(x,y,a,b,col=navy,lw=1):
 c.setStrokeColor(HexColor(col));c.setLineWidth(lw);c.line(x,y,a,b)
def arrow(x,y,x2):
 line(x,y,x2-1,y);line(x2-5,y+2,x2-1,y);line(x2-5,y-2,x2-1,y)
for x,w,col in [(0,106,'#eef3f7'),(124,122,pale),(264,126,pale),(408,106,'#eef3f7')]:
 c.setFillColor(HexColor(col));c.roundRect(x,2,w,82,3,stroke=0,fill=1)
for x in (106,246,390):arrow(x+2,42,x+16)
txt(53,69,'Event window','B',10);txt(53,55,'1,000 events')
for i in range(4):
 x=10+i*22
 line(x,36,x+19,36,'#8ca4b0',.7)
 for k in range(6):
  up=(i*3+k*2)%5<3
  line(x+1+k*3,36,x+1+k*3,36+(1 if up else -1)*(3+(k*3+i*7)%8),green if up else '#bb4c21',1.3)
txt(53,11,'4 updates per window','R',8.4)
txt(185,69,'Time surfaces','B',10)
txt(185,55,'5, 20 and 80 ms')
for j,color in enumerate(['#ae451f','#3365af',green]):
 x=140+32*j
 for i in range(6):
  for k in range(5):
   v=(i+k*2+j)%6; c.setFillColor(HexColor(color if v<1+j else '#c0d8d4'));c.rect(x+i*4,26+4*k,3.3,3.3,fill=1,stroke=0)
txt(185,11,'3 scales × 2 polarities','R',8.4)
txt(327,69,'Local Hebbian update','B',9.8)
txt(327,54,'3 × 3 spatial filters')
txt(327,38,'Update a 3 × 3 matrix','R',9)
txt(327,25,'at each pixel and polarity','R',9)
txt(327,11,'6 extra channels','B',8.5,green)
txt(461,69,'EV-FlowNet','B',10)
txt(461,54,'12 input channels')
line(417,47,505,47,'#b3cbd4',.6)
for i,l in enumerate(['Direct flow','Affine','Affine + depth']):txt(461,35-12*i,l,'B',8.7)
c.save()
