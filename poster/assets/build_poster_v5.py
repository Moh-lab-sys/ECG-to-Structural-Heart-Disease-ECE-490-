from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.dml import MSO_LINE
from pptx.oxml.ns import qn
from lxml import etree

OUT='/home/user/ECG-to-Structural-Heart-Disease-ECE-490-/poster/ECG_SHD_poster_v5.pptx'
RED='A6284F'; BLUE='1A7DBF'; INK='1E2229'; BODY='2B303A'; MUTE='5B6270'; GRID='E3E6EA'; GOLD='B8860B'
CARD='F2F4F7'; LINE='D9DDE3'; PINK='F7E9EE'; BG='F3F5F8'; SOFTBLUE='E6F1FA'; GREY='8A919C'
rgb=lambda h: RGBColor.from_string(h); I=Inches
prs=Presentation(); prs.slide_width=Emu(int(46.81*914400)); prs.slide_height=Emu(int(33.11*914400))
s=prs.slides.add_slide(prs.slide_layouts[6]); sp=s.shapes
f=s.background.fill; f.solid(); f.fore_color.rgb=rgb(BG)

def shadow(shape):
    eff=etree.SubElement(shape._element.spPr,qn('a:effectLst'))
    sh=etree.SubElement(eff,qn('a:outerShdw'),blurRad='101600',dist='38100',dir='5400000',algn='bl',rotWithShape='0')
    c=etree.SubElement(sh,qn('a:srgbClr'),val='7A8494'); etree.SubElement(c,qn('a:alpha'),val='22000')
def rect(x,y,w,h,fill,line=None,name='shape',adj=None,shp=MSO_SHAPE.ROUNDED_RECTANGLE,lw=12700,shd=False):
    b=sp.add_shape(shp,I(x),I(y),I(w),I(h)); b.name=name
    if adj is not None and shp==MSO_SHAPE.ROUNDED_RECTANGLE: b.adjustments[0]=adj
    b.fill.solid(); b.fill.fore_color.rgb=rgb(fill)
    if line: b.line.color.rgb=rgb(line); b.line.width=Emu(lw)
    else: b.line.fill.background()
    b.shadow.inherit=False
    if shd: shadow(b)
    return b
def text(x,y,w,h,paras,anchor='t',name='Text'):
    tb=sp.add_textbox(I(x),I(y),I(w),I(h)); tb.name=name
    tf=tb.text_frame; tf.word_wrap=True
    tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
    tf.vertical_anchor={'t':MSO_ANCHOR.TOP,'m':MSO_ANCHOR.MIDDLE,'b':MSO_ANCHOR.BOTTOM}[anchor]
    first=True
    for p in paras:
        align=PP_ALIGN.LEFT; space=0
        if isinstance(p,dict): align={'l':PP_ALIGN.LEFT,'c':PP_ALIGN.CENTER,'r':PP_ALIGN.RIGHT}[p.get('align','l')]; space=p.get('space',0); runs=p['runs']
        else: runs=p
        para=tf.paragraphs[0] if first else tf.add_paragraph(); first=False
        para.alignment=align
        if space: para.space_before=Pt(space)
        for (t,sz,b,c,it,font) in runs:
            r=para.add_run(); r.text=t; ft=r.font; ft.size=Pt(sz); ft.bold=b; ft.italic=it; ft.color.rgb=rgb(c); ft.name=font
    return tb
R=lambda t,sz=22,b=False,c=BODY,it=False,font='Calibri':(t,sz,b,c,it,font)
def line(x1,y1,x2,y2,col,w,name='line',arrow=False):
    ln=sp.add_connector(1,I(x1),I(y1),I(x2),I(y2)); ln.line.color.rgb=rgb(col); ln.line.width=Pt(w); ln.name=name
    if arrow: etree.SubElement(ln.line._get_or_add_ln(),qn('a:tailEnd'),type='triangle')
def card(x,y,w,h,kicker,title,dark=False):
    rect(x,y,w,h,INK if dark else 'FFFFFF',None if dark else LINE,'card',0.03,shd=True)
    if kicker: text(x+0.5,y+0.4,w-1,0.4,[[R(kicker.upper(),18,True,RED)]],'t','kicker')
    if title: text(x+0.5,y+0.8,w-1,0.9,[[R(title,36,True,INK,font='Cambria')]],'t','card title')

# ============ HERO ============
sp.add_picture('hero5.jpg',0,0,I(46.81),I(5.0)).name='hero banner (rendered ECG + heart)'
text(0.9,0.35,32,2.6,[[R('Reading structural heart disease',80,True,'FFFFFF',font='Cambria')],[R('from a 10-second ECG',80,True,'FFFFFF',font='Cambria')]],'t','title')
text(0.9,3.0,34,0.8,[[R('Reading the raw waveform beats ECG measurements by +0.07 AUROC, and our ResNet outperforms the published EchoNext-Mini.',32,True,'F6B8CB')]],'t','takeaway')
text(0.9,4.2,36,0.6,[[R('Hayam Itani and Mohammad Barakeh',26,True,'FFFFFF'),R('   ·   EECE 490/690   ·   American University of Beirut   ·   December 2026',24,False,'C9CED6')]],'t','authors')

# ============ ROW 1: problem | training choices | limitations ============
Y1=5.5; H1=5.0
x=0.9; w=11.0
card(x,Y1,w,H1,'The problem','Echo: costly. ECG: nearly free.')
text(x+0.5,Y1+1.65,w-1,1.2,[[R('Can the ECG decide who gets an echocardiogram first? A triage step, not a diagnosis.',23,False,BODY)]],'t','problem text')
for i,(t,c) in enumerate([('SHD',RED),('Reduced EF',BLUE),('Valvular',BLUE),('LVH',BLUE)]):
    cw=4.8; xx=x+0.5+(i%2)*(cw+0.2); yy=Y1+3.0+(i//2)*0.8
    rect(xx,yy,cw,0.68,PINK if c==RED else CARD,RED if c==RED else LINE,'chip',0.25)
    text(xx,yy,cw,0.68,[{'align':'c','runs':[R(t,20,True,RED if c==RED else INK)]}],'m','chip label')
text(x+0.5,Y1+4.55,w-1,0.35,[[R('82,543 ECGs · 5,442 test patients (official split)',16,False,MUTE,True)]],'t','data note')

# ---- training choices ----
x=12.4; w=22.0
card(x,Y1,w,H1,'Training choices','Balanced loss and tuned thresholds')
# design matrix
mx0=x+0.5; lw_=2.0; cwid=2.8
text(mx0+lw_,Y1+1.65,cwid,0.45,[{'align':'c','runs':[R('SHD',20,True,INK)]}],'m','hdr shd')
text(mx0+lw_,Y1+2.05,cwid,0.4,[{'align':'c','runs':[R('threshold 0.5',16,False,MUTE)]}],'m','hdr shd sub')
text(mx0+lw_+cwid+0.15,Y1+1.65,cwid,0.45,[{'align':'c','runs':[R('3 diseases',20,True,INK)]}],'m','hdr 3d')
text(mx0+lw_+cwid+0.15,Y1+2.05,cwid,0.4,[{'align':'c','runs':[R('threshold tuned',16,False,MUTE)]}],'m','hdr 3d sub')
grid=[[('A','AUROC 0.835',BLUE,False),('C','blue bars →',BLUE,False)],
      [('B','AUROC 0.832',BLUE,False),('D','run pending',GREY,True)]]
for r,lab in enumerate(['Plain loss','Balanced loss']):
    yy=Y1+2.55+r*1.0
    text(mx0,yy,lw_-0.1,0.9,[[R(lab,19,True,INK)]],'m','row '+lab)
    for cidx in range(2):
        k,txt,col,dash=grid[r][cidx]
        cx=mx0+lw_+cidx*(cwid+0.15)
        b=rect(cx,yy,cwid,0.9,'FFFFFF' if not dash else CARD,col,'matrix cell '+k,0.12,lw=22225)
        if dash: b.line.dash_style=MSO_LINE.DASH
        text(cx,yy,cwid,0.9,[{'align':'c','runs':[R(k+'  ',22,True,col),R(txt,17,False,INK)]}],'m','matrix text '+k)
text(mx0,Y1+4.55,8.4,0.35,[[R('Gold bars: balanced loss at 0.5 (extra run)',15,False,MUTE,True)]],'t','matrix note')
# recall chart
cx0=x+9.4
text(cx0,Y1+1.45,5.6,0.45,[[R('Recall on the 3 other diseases',21,True,RED)]],'t','chart title')
text(cx0+4.9,Y1+1.5,7.2,0.4,[{'align':'r','runs':[R('■ ',16,True,GREY),R('plain, 0.5  ',16,False,BODY),R('■ ',16,True,BLUE),R('plain, tuned  ',16,False,BODY),R('■ ',16,True,GOLD),R('balanced, 0.5',16,False,BODY)]}],'t','chart legend')
groups=[('Reduced EF',(0.670,0.774,0.898),(0.65,0.52,0.37)),('Valvular',(0.375,0.689,0.846),(0.48,0.35,0.27)),('LVH',(0.464,0.721,0.776),(0.45,0.35,0.34))]
gw=4.15; bwd=1.05; base_y=Y1+4.0; hs=1.95
for gi,(gname,rec,prec) in enumerate(groups):
    gx=cx0+0.1+gi*gw
    for bi,(v,col) in enumerate(zip(rec,[GREY,BLUE,GOLD])):
        bx_=gx+0.2+bi*(bwd+0.1); hh=v*hs
        rect(bx_,base_y-hh,bwd,hh,col,None,'recall bar',0.08)
        text(bx_-0.2,base_y-hh-0.38,bwd+0.4,0.36,[{'align':'c','runs':[R(f'{v*100:.0f}%',16,True,INK)]}],'b','recall value')
    text(gx,base_y+0.05,gw-0.2,0.4,[{'align':'c','runs':[R(gname,19,True,INK)]}],'t','group name')
    text(gx-0.1,base_y+0.45,gw,0.35,[{'align':'c','runs':[R('precision %s · %s · %s'%tuple(f'{p*100:.0f}' for p in prec)+'%',15,False,MUTE,True)]}],'t','precision note')
line(cx0+0.1,base_y,cx0+0.1+3*gw-0.2,base_y,'888888',1.5,'baseline')

# ---- limitations ----
x=34.9; w=11.0
card(x,Y1,w,H1,'Be honest','Limitations')
lims=['A targeted 2% change fools the model.','Tested only on EchoNext: set thresholds per clinic.','Everyone was already referred for an echo (42.6% have SHD).']
for i,t in enumerate(lims):
    yy=Y1+1.75+i*1.05
    rect(x+0.5,yy+0.1,0.24,0.24,RED,None,'dot',shp=MSO_SHAPE.OVAL)
    text(x+1.0,yy,w-1.5,1.0,[[R(t,21,False,BODY)]],'t','limit')

# ============ ROW 2: THE JUMPS ============
Y2=11.0; H2=7.2
rect(0.9,Y2,45.0,H2,'FFFFFF',LINE,'jumps panel',0.025,shd=True)
text(1.5,Y2+0.3,20,0.4,[[R('The story in one picture'.upper(),18,True,RED)]],'t','kicker')
text(1.5,Y2+0.65,26,0.8,[[R('Three jumps in SHD detection (AUROC)',36,True,INK,font='Cambria')]],'t','jumps title')
base=Y2+6.05; K=2.75/0.344
bars=[('SVM','measurements',0.742,GREY),('XGBoost','measurements',0.764,GREY),('1D CNN','per-lead filters',0.835,BLUE),('2D CNN','pseudo-image',0.826,BLUE),('RNN','conv + GRU',0.830,BLUE),('1D ResNet','Hayam’s final model',0.844,RED)]
slot=4.3; bw=3.4; bx0=1.5
for i,(n,sub,v,c) in enumerate(bars):
    xx=bx0+i*slot+(slot-bw)/2; hh=(v-0.5)*K
    rect(xx,base-hh,bw,hh,c,None,'bar '+n,0.05)
    text(xx,base-hh-0.75,bw,0.7,[{'align':'c','runs':[R(f'{v:.3f}',34,True,RED if c==RED else INK)]}],'b','value '+n)
    text(bx0+i*slot,base+0.1,slot,0.45,[{'align':'c','runs':[R(n,22,True,INK)]}],'t','name '+n)
    text(bx0+i*slot,base+0.55,slot,0.4,[{'align':'c','runs':[R(sub,18,False,MUTE)]}],'t','sub '+n)
line(bx0,base,bx0+6*slot,base,'888888',1.5,'baseline')
def pill(i0,i1,label,c):
    xx=bx0+i0*slot+0.35; ww=(i1-i0+1)*slot-0.7
    rect(xx,Y2+1.55,ww,0.7,c,None,'jump pill',0.5)
    text(xx,Y2+1.55,ww,0.7,[{'align':'c','runs':[R(label,21,True,'FFFFFF')]}],'m','jump label')
pill(0,1,'JUMP 1 · measurements stall',GREY)
pill(2,3,'JUMP 2 · CNNs read the waveform',BLUE)
pill(4,4,'JUMP 3 · RNN',BLUE)
pill(5,5,'FINAL MODEL',RED)
text(bx0+0.3,Y2+2.35,2*slot-0.6,0.9,[{'align':'c','runs':[R('+0.07 ',54,True,RED),R('AUROC gained',22,True,INK)]}],'m','jump callout')
line(bx0+2*slot-0.7,Y2+3.0,bx0+2*slot+0.25,Y2+3.5,RED,5,'jump arrow',True)
line(28.0,Y2+0.5,28.0,Y2+H2-0.5,LINE,1.5,'divider')
text(28.8,Y2+0.3,16,0.4,[[R('Same jump on every label'.upper(),18,True,RED)]],'t','kicker')
text(28.8,Y2+0.65,16.4,0.8,[[R('Not just SHD',36,True,INK,font='Cambria')]],'t','db title')
ax0=32.6; ax1=44.4; lo=0.69; hi=0.92; X=lambda v: ax0+(v-lo)/(hi-lo)*(ax1-ax0)
rows=[('SHD',0.764,0.830,0.844),('Reduced EF',0.774,0.895,0.905),('Valvular',0.760,0.808,0.828),('LVH',0.715,0.762,0.777)]
for j,(lab,a,b,c) in enumerate(rows):
    yy=Y2+2.55+j*0.88
    text(28.8,yy-0.3,3.4,0.6,[[R(lab,22,True,INK)]],'m','row '+lab)
    line(X(a),yy,X(c),yy,LINE,6,'span '+lab)
    for v,col in [(a,GREY),(b,BLUE),(c,RED)]:
        d=0.42; rect(X(v)-d/2,yy-d/2,d,d,col,'FFFFFF','dot',shp=MSO_SHAPE.OVAL,lw=28575)
    text(X(a)-1.5,yy-0.62,1.8,0.4,[{'align':'c','runs':[R(f'{a:.2f}',19,True,MUTE)]}],'m','val a')
    text(X(c)-0.3,yy-0.62,1.8,0.4,[{'align':'c','runs':[R(f'{c:.2f}',19,True,RED)]}],'m','val c')
ly=Y2+6.4
for k,(lab,col) in enumerate([('measurements (XGBoost)',GREY),('RNN',BLUE),('1D ResNet',RED)]):
    lx=[29.0,35.4,39.2][k]
    rect(lx,ly+0.08,0.3,0.3,col,None,'legend dot',shp=MSO_SHAPE.OVAL)
    text(lx+0.45,ly,5.5,0.5,[[R(lab,18,False,BODY)]],'m','legend '+lab)
text(28.8,Y2+5.85,16.4,0.5,[[R('Measurements: our own random split. Waveform models: official test split.',17,False,MUTE,True)]],'t','split note')

# ============ ROW 3: BEYOND THE BASELINES ============
Y5=18.7; H5=5.3
rect(0.9,Y5,45.0,H5,'FFFFFF',LINE,'beyond panel',0.025,shd=True)
text(1.5,Y5+0.35,20,0.4,[[R('Beyond the baselines'.upper(),18,True,RED)]],'t','kicker')
text(1.5,Y5+0.7,30,0.8,[[R('Three data-centric approaches and fusion',36,True,INK,font='Cambria')]],'t','beyond title')
# status legend (top right)
for k,(lab,col) in enumerate([('RESULTS',BLUE),('BUILT · RUN PENDING',GOLD),('NOT IMPLEMENTED',GREY)]):
    lx=[30.6,34.3,40.6][k]; ww=[3.3,5.9,4.7][k]
    rect(lx,Y5+0.75,ww,0.6,col,None,'legend chip',0.5)
    text(lx,Y5+0.75,ww,0.6,[{'align':'c','runs':[R(lab,17,True,'FFFFFF')]}],'m','legend chip label')
tiles=[('Confident learning',GOLD,'BUILT · RUN PENDING','4-fold out-of-fold predictions flag likely label errors; drop them, retrain, compare.'),
       ('Data augmentation',GOLD,'BUILT · RUN PENDING','Random amplitude scaling, noise and circular shifts applied while training.'),
       ('Conditional GAN',GOLD,'BUILT · RUN PENDING','Synthetic ECGs at soft label probabilities, mixed into training and compared with real-only.'),
       ('Fusion: waveform + age, sex',BLUE,'RESULTS',None),
       ('Three-way fusion',GREY,'NOT IMPLEMENTED','Waveform + tabular + rendered-image features in one head. The image branch (ecg_plot + ResNet-18) is built, not yet run.')]
tw=(43.8-4*0.35)/5; ty=Y5+1.7; th=3.4
for i,(name,col,status,desc) in enumerate(tiles):
    tx=1.5+i*(tw+0.35)
    b=rect(tx,ty,tw,th,'FFFFFF' if status!='BUILT · RUN PENDING' else CARD,col if status!='BUILT · RUN PENDING' else LINE,'tile',0.05,lw=28575 if status!='BUILT · RUN PENDING' else 12700)
    if status=='NOT IMPLEMENTED': b.line.dash_style=MSO_LINE.DASH
    rect(tx+0.3,ty+0.28,tw-0.6,0.5,col,None,'status chip',0.5)
    text(tx+0.3,ty+0.28,tw-0.6,0.5,[{'align':'c','runs':[R(status,16,True,'FFFFFF')]}],'m','status')
    text(tx+0.3,ty+0.95,tw-0.6,0.5,[[R(name,24,True,INK)]],'t','tile name')
    if desc: text(tx+0.3,ty+1.55,tw-0.6,1.95,[[R(desc,22,False,BODY)]],'t','tile text')
    else:
        text(tx+0.3,ty+1.45,tw-0.6,0.8,[[R('+0.005',40,True,RED),R(' SHD',20,True,INK)]],'m','fusion stat 1')
        text(tx+0.3,ty+2.15,tw-0.6,0.7,[[R('+0.011',40,True,RED),R(' valvular',20,True,INK)]],'m','fusion stat 2')
        text(tx+0.3,ty+2.9,tw-0.6,0.6,[[R('AUROC gained, significant. Late fusion matches.',17,False,MUTE,True)]],'t','fusion note')

# ============ ROW 4: RESULTS ============
Y3=24.5; H3=5.2; CX=[0.9,12.3,23.7,35.1]; W=10.8
card(CX[0],Y3,W,H3,'Result','Beats the published model')
text(CX[0]+0.5,Y3+1.65,6.3,1.3,[[R('0.844',80,True,RED)]],'m','big ours')
text(CX[0]+0.5,Y3+2.95,6.3,0.45,[[R('Our ResNet · CI 0.834–0.854',19,True,INK)]],'t','lbl ours')
text(CX[0]+0.5,Y3+3.5,6.3,1.0,[[R('0.820',54,True,BLUE)]],'m','big mini')
text(CX[0]+0.5,Y3+4.5,6.3,0.45,[[R('EchoNext-Mini [2] · CI 0.809–0.831',19,True,INK)]],'t','lbl mini')
kk=2.9/0.344
for xx,v,c in [(CX[0]+7.3,0.844,RED),(CX[0]+9.0,0.820,BLUE)]:
    rect(xx,Y3+4.9-(v-0.5)*kk,1.4,(v-0.5)*kk,c,None,'compare bar',0.08)
card(CX[1],Y3,W,H3,'Result','Fewer unneeded echoes')
text(CX[1]+0.5,Y3+1.5,W-1,0.5,[[R('94 to 269 fewer per 1,000 people',22,True,RED)]],'t','echo stat')
data=[('SHD',654,748),('Reduced EF',399,668),('Valvular',500,655),('LVH',616,746)]
lx=CX[1]+0.5; bx=lx+2.2; sc=(W-1-2.2-0.9)/800
for j,(lab,a,b) in enumerate(data):
    yy=Y3+2.05+j*0.67
    text(lx,yy,2.1,0.62,[[R(lab,19,True,INK)]],'m','row '+lab)
    rect(bx,yy,a*sc,0.27,RED,None,'bar ours',0.2); text(bx+a*sc+0.1,yy-0.07,0.9,0.4,[[R(str(a),17,True,INK)]],'m','v')
    rect(bx,yy+0.32,b*sc,0.27,BLUE,None,'bar xgb',0.2); text(bx+b*sc+0.1,yy+0.25,0.9,0.4,[[R(str(b),17,False,MUTE)]],'m','v')
text(CX[1]+0.5,Y3+4.82,W-1,0.35,[[R('■ ',17,True,RED),R('our ResNet   ',17,False,BODY),R('■ ',17,True,BLUE),R('ECG measurements, 90% sensitivity',17,False,BODY)]],'t','legend')
card(CX[2],Y3,W,H3,'Result','Easy to fool')
text(CX[2]+0.5,Y3+1.5,W-1,0.5,[[R('A 2% targeted change drops AUROC to 0.61',22,True,RED)]],'t','attack stat')
rb=[('Clean ECG',0.815,BLUE),('Noise (5 dB)',0.804,BLUE),('Chest leads only',0.768,BLUE),('Lead I only',0.684,BLUE),('2% attack',0.611,RED),('5% attack',0.373,RED)]
lx=CX[2]+0.5; bx=lx+2.9; sc=(W-1-2.9-0.9)/0.9
for j,(lab,v,c) in enumerate(rb):
    yy=Y3+2.05+j*0.5
    text(lx,yy,2.8,0.45,[[R(lab,18,True,INK)]],'m','row')
    rect(bx,yy+0.04,v*sc,0.35,c,None,'bar',0.2); text(bx+v*sc+0.1,yy,0.9,0.45,[[R(f'{v:.2f}',18,True,INK)]],'m','v')
card(CX[3],Y3,W,H3,'Explainable','What the model looks at')
text(CX[3]+0.5,Y3+1.5,W-1,0.5,[[R('The attribution peaks on the QRS complex',22,True,RED)]],'t','saliency stat')
pw=7.9; pic=sp.add_picture('saliency.png',I(CX[3]+(W-pw)/2),I(Y3+2.15),I(pw),I(pw*462/1200)); pic.name='saliency figure'
pic._element.spPr.find(qn('a:prstGeom')).set('prst','roundRect')

# ============ TAKE-HOME ============
Y4=30.2; H4=2.3
rect(0.9,Y4,45.0,H4,INK,None,'take-home band',0.08,shd=True)
msgs=['A small 1D ResNet reads structural heart disease from a 10-second ECG better than the published EchoNext-Mini.',
      'Used as a filter before echocardiography, it would avoid many unneeded echoes.',
      'It is easy to fool and tested only on EchoNext, so each clinic must set its own threshold.']
mw=12.6
for i,m in enumerate(msgs):
    x=1.5+i*(mw+0.5)
    rect(x,Y4+0.75,0.8,0.8,INK,'F6B8CB','tb',shp=MSO_SHAPE.OVAL,lw=22225)
    text(x,Y4+0.75,0.8,0.8,[{'align':'c','runs':[R(str(i+1),26,True,'FFFFFF')]}],'m','tn')
    text(x+1.1,Y4+0.15,mw-1.2,2.0,[[R(m,24,True,'FFFFFF')]],'m','take text')
rect(41.4,Y4+0.25,1.8,1.8,'FFFFFF',None,'qr bg',0.08)
sp.add_picture('qr.png',I(41.52),I(Y4+0.37),I(1.56),I(1.56)).name='QR code to the repository'
text(43.4,Y4+0.3,2.4,1.7,[[R('Scan for code and full report',17,True,'FFFFFF')]],'m','qr caption')
text(0.9,32.62,45,0.4,[[R('Ethics: de-identified data used under the PhysioNet data use agreement; the score orders the echo queue and does not diagnose. [1] Elias, Finer. EchoNext v1.1.1. PhysioNet 2026.  [2] Hughes et al. EchoNext-Mini. NEJM AI 3(5) 2026.  [3] Poterucha et al. Nature 644:221–230, 2025.  [4] He et al. CVPR 2016.',15,False,MUTE)]],'t','footer')

prs.save(OUT); print('saved')
