import numpy as np
from PIL import Image, ImageFilter, ImageDraw
W_IN,H_IN,DPI=46.81,5.0,120
W,H=int(W_IN*DPI),int(H_IN*DPI)
px=lambda inch: inch*DPI
rng=np.random.default_rng(3)
# --- background gradient: ink -> deep crimson glow on the right
xs=np.linspace(0,1,W)[None,:,None]; ys=np.linspace(0,1,H)[:,None,None]
base=np.array([14,17,24],float)
crim=np.array([120,22,58],float)
cx,cy=0.835,0.52
d=np.sqrt(((xs-cx)*W_IN/6)**2+((ys-cy)*H_IN/6)**2)
glow=np.exp(-(d**2)/0.45)
bg=base+(crim-base)*np.clip(glow*0.95+ (xs**3)*0.25,0,1)
img=Image.fromarray(np.clip(bg*np.ones((H,W,1)),0,255).astype('uint8'),'RGB').convert('RGBA')
# --- ECG paper grid
g=Image.new('RGBA',(W,H),(0,0,0,0)); dg=ImageDraw.Draw(g)
step=px(0.2)
k=0; x=0.0
while x<W:
    major=(k%5==0); dg.line([(x,0),(x,H)],fill=(255,120,160,34 if major else 12),width=2 if major else 1); x+=step; k+=1
k=0; y=0.0
while y<H:
    major=(k%5==0); dg.line([(0,y),(W,y)],fill=(255,120,160,34 if major else 12),width=2 if major else 1); y+=step; k+=1
img=Image.alpha_composite(img,g)
# --- ECG waveform
def beat(t):
    gs=lambda m,s,a: a*np.exp(-((t-m)**2)/(2*s*s))
    return gs(0.16,0.045,0.13)+gs(0.285,0.012,-0.10)+gs(0.31,0.014,1.0)+gs(0.335,0.013,-0.28)+gs(0.52,0.075,0.26)
def trace(period,amp,y0,jit=0.0,phase=0.0):
    X=np.linspace(0,W_IN,6000); T=((X/period)+phase)%1.0
    Y=beat(T)+rng.normal(0,0.004,X.shape)*jit
    return X, y0-Y*amp
def draw_line(layer_draw,X,Y,w,col):
    pts=[(px(a),px(b)) for a,b in zip(X,Y)]
    layer_draw.line(pts,fill=col,width=w,joint='curve')
def glow_layer(lines):
    L=Image.new('RGBA',(W,H),(0,0,0,0)); dl=ImageDraw.Draw(L)
    for X,Y,w,col in lines: draw_line(dl,X,Y,w,col)
    return L
def add_glow(base,L,blurs=(26,10,3)):
    out=base
    for b in blurs: out=Image.alpha_composite(out,L.filter(ImageFilter.GaussianBlur(b)))
    return Image.alpha_composite(out,L)
# faint background leads
faint=[]
for i,(per,amp,y0,ph) in enumerate([(3.1,1.3,1.1,0.1),(3.9,1.1,2.0,0.5),(2.8,1.2,4.7,0.3),(3.5,1.0,5.3,0.8)]):
    X,Y=trace(per,amp,y0,0.4,ph); faint.append((X,Y,3,(255,150,185,60)))
img=add_glow(img,glow_layer(faint),blurs=(6,))
# heart (parametric), outline layers
t=np.linspace(0,2*np.pi,1500)
hx=16*np.sin(t)**3; hy=13*np.cos(t)-5*np.cos(2*t)-2*np.cos(3*t)-np.cos(4*t)
S=0.135; HX=39.8; HY=2.17
heart=[]
for s,a,w in [(1.0,255,7),(0.88,150,4),(0.76,90,3),(0.64,55,2)]:
    heart.append((HX+hx*S*s,HY-hy*S*s,w,(255,110,150,a)))
img=add_glow(img,glow_layer(heart),blurs=(34,14,5))
# main hero trace across full width, big QRS
X,Y=trace(4.7,2.35,2.75,0.0,0.62)
main=glow_layer([(X,Y,10,(255,60,110,255)),(X,Y,4,(255,235,240,255))])
ramp=np.clip((np.linspace(0,W_IN,W)-17)/16,0,1)**1.2*0.88+0.12
al=np.array(main.getchannel('A'),float)*ramp[None,:]
main.putalpha(Image.fromarray(al.astype('uint8')))
img=add_glow(img,main,blurs=(30,12,4))
# left darkening for title legibility
L=Image.new('RGBA',(W,H),(0,0,0,0)); a=np.zeros((H,W),np.uint8)
xx=np.linspace(0,1,W); a[:,:]=(np.clip(1-xx/0.62,0,1)**1.3*150).astype(np.uint8)[None,:]
L.putalpha(Image.fromarray(a)); img=Image.alpha_composite(img,Image.merge('RGBA',(Image.new('L',(W,H),8),Image.new('L',(W,H),10),Image.new('L',(W,H),16),Image.fromarray(a))))
img.convert('RGB').save('hero5.jpg',quality=92)
print(img.size)
