import copy
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.dml import MSO_LINE

SRC='/tmp/claude-0/s/642780034320/scratchpad/her.pptx'
OUT='/home/user/ECG-to-Structural-Heart-Disease-ECE-490-/poster/ECG_SHD_poster_v6.pptx'
RED='A6284F'; BLUE='1A7DBF'; INK='1E2229'; BODY='2B303A'; MUTE='5B6270'; GOLD='B8860B'
CARD='F2F4F7'; LINE='D9DDE3'; PINK='F7E9EE'; GREY='8A919C'
rgb=lambda h: RGBColor.from_string(h); I=Inches
prs=Presentation(SRC); s=prs.slides[0]; sp=s.shapes
panel_tpl=[x for x in sp if x.name=='panel 6'][0]._element
badge_tpl=[x for x in sp if x.name=='Shape 7'][0]._element
for x in list(sp):
    if x.name in ('space for Mohammad','Text 5'): x._element.getparent().remove(x._element)

def clone(tpl,name,x,y,w,h):
    el=copy.deepcopy(tpl); sp._spTree.append(el); shp=sp[-1]; shp.name=name
    shp.left,shp.top,shp.width,shp.height=I(x),I(y),I(w),I(h); return shp
def text(x,y,w,h,paras,anchor='t',name='Text'):
    tb=sp.add_textbox(I(x),I(y),I(w),I(h)); tb.name=name
    tf=tb.text_frame; tf.word_wrap=True
    tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
    tf.vertical_anchor={'t':MSO_ANCHOR.TOP,'m':MSO_ANCHOR.MIDDLE,'b':MSO_ANCHOR.BOTTOM}[anchor]
    first=True
    for p in paras:
        al=PP_ALIGN.LEFT; sb=0
        if isinstance(p,dict): al={'l':PP_ALIGN.LEFT,'c':PP_ALIGN.CENTER}[p.get('align','l')]; sb=p.get('space',0); runs=p['runs']
        else: runs=p
        para=tf.paragraphs[0] if first else tf.add_paragraph(); first=False
        para.alignment=al
        if sb: para.space_before=Pt(sb)
        for (t,sz,b,c,it,font) in runs:
            r=para.add_run(); r.text=t; f=r.font; f.size=Pt(sz); f.bold=b; f.italic=it; f.color.rgb=rgb(c); f.name=font
    return tb
R=lambda t,sz=23,b=False,c=BODY,it=False,font='Calibri':(t,sz,b,c,it,font)
def rbox(x,y,w,h,fill,line,name,adj=0.12,dash=False,lw=15875):
    b=sp.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,I(x),I(y),I(w),I(h)); b.name=name; b.adjustments[0]=adj
    b.fill.solid(); b.fill.fore_color.rgb=rgb(fill)
    if line: b.line.color.rgb=rgb(line); b.line.width=Emu(lw)
    else: b.line.fill.background()
    if dash: b.line.dash_style=MSO_LINE.DASH
    b.shadow.inherit=False; return b
def card(n,title,x,y,w,h):
    clone(panel_tpl,f'panel {n}',x,y,w,h); clone(badge_tpl,f'badge {n}',x+0.4,y+0.4,0.8,0.8)
    text(x+0.4,y+0.4,0.8,0.8,[{'align':'c','runs':[R(str(n),30,True,'FFFFFF')]}],'m',f'badge number {n}')
    text(x+1.4,y+0.33,w-1.7,0.92,[[R(title,38,True,INK,font='Cambria')]],'m',f'title {n}')

X=0.9; W=22.2; IX=X+0.4; IW=W-0.8
Y=4.3; G=0.5
H=[4.4,4.2,9.5,4.3,3.7]   # sums to 26.1 -> ends at 32.4
ys=[Y]
for h in H[:-1]: ys.append(ys[-1]+h+G)

# ---- 1 ----
y=ys[0]; card(1,'The question and the data',X,y,W,H[0])
text(IX,y+1.45,IW,1.5,[[R('An echocardiogram confirms structural heart disease but is costly; an ECG is nearly free. Can the ECG decide who gets an echo first? A triage step, not a diagnosis.',27)]],'t','text 1')
for i,(t,c) in enumerate([('SHD',RED),('Reduced EF',BLUE),('Valvular',BLUE),('LVH',BLUE)]):
    cw=4.9; gx=(IW-4*cw)/3; xx=IX+i*(cw+gx)
    rbox(xx,y+3.1,cw,0.85,PINK if c==RED else CARD,RED if c==RED else LINE,'chip',0.25)
    text(xx,y+3.1,cw,0.85,[{'align':'c','runs':[R(t,21,True,RED if c==RED else INK)]}],'m','chip label')

# ---- 2: Jump 1 ----
y=ys[1]; card(2,'Jump 1: measurements alone',X,y,W,H[1])
text(IX,y+1.4,6.0,1.4,[[R('0.764',80,True,RED)]],'m','stat jump1')
text(IX+6.2,y+1.4,IW-6.2,1.7,[[R('XGBoost on age, sex and ECG-machine measurements (SHD AUROC). SVM reaches 0.742. Set to catch 90% of patients, XGBoost is right only 61% of the time it flags one.',26)]],'t','text jump1')
text(IX,y+3.15,IW,0.9,[[R('Our own random split of the table, not the official test split.',20,False,MUTE,True)]],'t','note jump1')

# ---- 3: Jump 2 (CNNs) ----
y=ys[2]; card(3,'Jump 2: CNNs read the raw waveform',X,y,W,H[2])
stats=[('0.835','1D CNN, SHD AUROC',RED),('0.826','2D CNN, SHD AUROC',RED),('+0.07','over measurements',BLUE)]
sw=IW/3
for i,(n,l,c) in enumerate(stats):
    text(IX+i*sw,y+1.35,sw-0.3,0.95,[[R(n,54,True,c)]],'m','stat '+n)
    text(IX+i*sw,y+2.3,sw-0.3,0.4,[[R(l,19,False,INK)]],'t','stat label')
text(IX,y+2.95,IW,1.0,[[R('SHD uses a fixed threshold of 0.5, and a balanced loss changes nothing (AUROC 0.832). ',21,True,INK),R('The other three diseases use a threshold tuned on validation data.',21,True,RED)]],'t','text jump2')
# table
tx=IX; lab_w=6.9; col_w=(IW-lab_w)/3; ty=y+4.1; hh=0.75; rh=0.88
text(tx,ty,lab_w,hh,[[R('Recall · precision, %',19,False,MUTE,True)]],'m','table hdr label')
for j,h in enumerate(['Reduced EF','Valvular','LVH']):
    text(tx+lab_w+j*col_w,ty,col_w,hh,[{'align':'c','runs':[R(h,21,True,INK)]}],'m','col hdr')
rows=[('1D CNN · plain loss','threshold tuned',[(77,52),(69,35),(72,35)],False),
      ('1D CNN · balanced loss','threshold 0.5',[(90,37),(85,27),(78,34)],False),
      ('2D CNN · plain loss','threshold tuned',[(83,47),(69,35),(78,33)],False),
      ('2D CNN · balanced loss','threshold 0.5',[(78,52),(98,17),(91,26)],True)]
for r,(name,sub,vals,bad) in enumerate(rows):
    yy=ty+hh+r*rh
    rbox(tx,yy,IW,rh-0.08,PINK if bad else CARD,RED if bad else LINE,'row bg',0.12,lw=12700)
    text(tx+0.3,yy,lab_w-0.3,rh-0.08,[[R(name,21,True,INK)],[R(sub,16,False,MUTE)]],'m','row label')
    for j,(rc,pr) in enumerate(vals):
        hot = bad and j in (1,2)
        text(tx+lab_w+j*col_w,yy,col_w,rh-0.08,[{'align':'c','runs':[R(f'{rc} · {pr}',24,True,RED if hot else INK)]}],'m','cell')
text(IX,ty+hh+4*rh+0.07,IW,0.75,[[R('The 2D CNN with balanced loss over-flags: it sends 88% of patients to echo for valvular disease (precision 17%).',23,True,RED)]],'t','callout')

# ---- 4: Jump 3 ----
y=ys[3]; card(4,'Jump 3: other architectures',X,y,W,H[3])
text(IX,y+1.4,5.6,1.4,[[R('0.830',80,True,RED)]],'m','stat jump3')
text(IX+6.2,y+1.35,IW-6.2,2.0,[[R('An RNN (convolution + bidirectional GRU), SHD AUROC. It lands within 0.01 to 0.02 of the ResNet on all four labels, so the gain comes from reading the waveform, not from one model.',26)]],'t','text jump3')
text(IX,y+3.35,IW,0.7,[[R('Autoencoder pre-training did not help (0.71 validation AUROC).',20,False,MUTE,True)]],'t','note jump3')

# ---- 5: pending ----
y=ys[4]; card(5,'Not finished yet',X,y,W,H[4])
items=[('RESULT',BLUE,'Fusing waveform with age and sex: +0.005 AUROC (SHD), +0.011 (valvular).'),
       ('BUILT, RUN PENDING',GOLD,'Confident learning, augmentation, conditional GAN; ECG images (ecg_plot library) with a fine-tuned pretrained ResNet-18.'),
       ('NOT IMPLEMENTED',GREY,'Three-way fusion of waveform, tabular data and image.')]
for i,(tag,col,txt) in enumerate(items):
    yy=y+1.45+i*0.72
    b=rbox(IX,yy+0.03,4.6,0.55,col,None,'tag',0.5)
    text(IX,yy+0.03,4.6,0.55,[{'align':'c','runs':[R(tag,15,True,'FFFFFF')]}],'m','tag label')
    text(IX+4.9,yy,IW-4.9,0.62,[[R(txt,22)]],'m','tag text')

prs.save(OUT); print('saved')
