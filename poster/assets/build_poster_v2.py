from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION
from pptx.oxml.ns import qn
from lxml import etree
import copy

OUT='/home/user/ECG-to-Structural-Heart-Disease-ECE-490-/poster/ECG_SHD_poster_v2.pptx'
RED='A6284F'; BLUE='1A7DBF'; INK='1E2229'; BODY='2B303A'; MUTE='5B6270'; GRID='E3E6EA'; GOLD='B8860B'
CARD='F2F4F7'; LINE='D9DDE3'; PINK='F7E9EE'; BG='F3F5F8'
rgb=lambda h: RGBColor.from_string(h)
I=Inches
prs=Presentation(); prs.slide_width=Emu(int(46.81*914400)); prs.slide_height=Emu(int(33.11*914400))
s=prs.slides.add_slide(prs.slide_layouts[6]); sp=s.shapes
bgf=s.background.fill; bgf.solid(); bgf.fore_color.rgb=rgb(BG)

def shadow(shape):
    spPr=shape._element.spPr
    eff=etree.SubElement(spPr,qn('a:effectLst'))
    sh=etree.SubElement(eff,qn('a:outerShdw'),blurRad='76200',dist='25400',dir='5400000',algn='bl',rotWithShape='0')
    c=etree.SubElement(sh,qn('a:srgbClr'),val='9AA1AC'); etree.SubElement(c,qn('a:alpha'),val='25000')

def rect(x,y,w,h,fill,line=None,name='shape',adj=None,shp=MSO_SHAPE.ROUNDED_RECTANGLE,lw=15875,shd=False):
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
            r=para.add_run(); r.text=t; f=r.font; f.size=Pt(sz); f.bold=b; f.italic=it; f.color.rgb=rgb(c); f.name=font
    return tb
R=lambda t,sz=21,b=False,c=BODY,it=False,font='Calibri':(t,sz,b,c,it,font)

def card(n,title,x,y,w,h,dark=False):
    rect(x,y,w,h,INK if dark else 'FFFFFF',None if dark else LINE,f'panel {n}',0.036,lw=12700,shd=True)
    rect(x+0.4,y+0.4,0.8,0.8,RED,None,f'badge {n}',shp=MSO_SHAPE.OVAL)
    text(x+0.4,y+0.4,0.8,0.8,[{'align':'c','runs':[R(str(n),30,True,'FFFFFF')]}],'m',f'badge number {n}')
    text(x+1.4,y+0.33,w-1.7,0.92,[[R(title,38,True,'FFFFFF' if dark else INK,font='Cambria')]],'m',f'title {n}')

def style_chart(ch,legend=True):
    ch.font.size=Pt(16); ch.font.name='Calibri'; ch.font.color.rgb=rgb(BODY); ch.has_title=False
    if legend:
        ch.has_legend=True; ch.legend.position=XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout=False
        ch.legend.font.size=Pt(17); ch.legend.font.color.rgb=rgb(BODY)
    else: ch.has_legend=False
def axes(ch,mn=0.5,mx=1.0,unit=0.1,cat_sz=18,reverse=False,fmt='0.0'):
    va=ch.value_axis; va.minimum_scale=mn; va.maximum_scale=mx; va.major_unit=unit
    va.has_major_gridlines=True; va.major_gridlines.format.line.color.rgb=rgb(GRID); va.major_gridlines.format.line.width=Pt(0.75)
    va.format.line.fill.background(); va.tick_labels.font.size=Pt(16); va.tick_labels.font.color.rgb=rgb(MUTE)
    va.tick_labels.number_format=fmt; va.tick_labels.number_format_is_linked=False
    ca=ch.category_axis; ca.tick_labels.font.size=Pt(cat_sz); ca.tick_labels.font.color.rgb=rgb(BODY)
    ca.format.line.color.rgb=rgb('888888'); ca.has_major_gridlines=False
    if reverse: ca.reverse_order=True; va.tick_label_position=XL_TICK_LABEL_POSITION.HIGH
def labels(pl,sz=16,fmt='0.000'):
    pl.has_data_labels=True; dl=pl.data_labels; dl.number_format=fmt; dl.number_format_is_linked=False
    dl.font.size=Pt(sz); dl.font.color.rgb=rgb(INK); dl.position=XL_LABEL_POSITION.OUTSIDE_END; dl.show_value=True
def chart(kind,x,y,w,h,cats,series,colors,mn=0.5,mx=1.0,unit=0.1,gap=40,lbl=16,cat_sz=18,legend=True,reverse=False,fmt='0.000',axfmt='0.0',overlap=0):
    cd=CategoryChartData(); cd.categories=cats
    for n,v in series: cd.add_series(n,v)
    gf=sp.add_chart(kind,I(x),I(y),I(w),I(h),cd); ch=gf.chart
    style_chart(ch,legend); axes(ch,mn,mx,unit,cat_sz,reverse,axfmt)
    pl=ch.plots[0]; pl.gap_width=gap; pl.overlap=overlap; labels(pl,lbl,fmt)
    for se,c in zip(pl.series,colors):
        se.format.fill.solid(); se.format.fill.fore_color.rgb=rgb(c); se.invert_if_negative=False
    gf.name='chart'; return gf,ch

# ================= HERO =================
sp.add_picture('hero.jpg',0,0,I(46.81),I(5.6)).name='hero banner (rendered ECG + heart)'
text(0.9,0.55,32,2.6,[[R('Reading structural heart disease',78,True,'FFFFFF',font='Cambria')],[R('from a 10-second ECG',78,True,'FFFFFF',font='Cambria')]],'t','title')
text(0.9,3.25,30,0.7,[[R('A deep-learning model that helps decide who needs an echocardiogram',34,False,'F6B8CB')]],'t','subtitle')
text(0.9,4.15,34,1.0,[[R('Hayam Itani and Mohammad Barakeh',28,True,'FFFFFF'),R('   ·   EECE 490/690 term project',26,False,'C9CED6')],
                        [R('Maroun Semaan Faculty of Engineering and Architecture, American University of Beirut   ·   December 2026',22,False,'C9CED6')]],'t','authors')

# ================= STAT STRIP =================
SY=5.15; SH=2.3
rect(0.9,SY,45.0,SH,'FFFFFF',LINE,'stat strip',0.12,lw=12700,shd=True)
stats=[('82,543','12-lead ECGs from the public EchoNext dataset',RED),
       ('0.844','SHD AUROC of our ResNet (95% CI 0.834–0.854)',RED),
       ('0.820','SHD AUROC of the published EchoNext-Mini [2]',BLUE),
       ('+0.07','AUROC gained by reading the waveform instead of measurements',RED),
       ('94 to 269','fewer echoes per 1,000 people at 90% sensitivity',BLUE)]
cw=45.0/5
for i,(n,l,c) in enumerate(stats):
    x=0.9+i*cw
    text(x+0.5,SY+0.2,cw-0.9,1.1,[{'align':'l','runs':[R(n,60,True,c)]}],'m',f'stat {i+1}')
    text(x+0.5,SY+1.3,cw-0.9,0.9,[[R(l,19,False,INK)]],'t',f'stat label {i+1}')
    if i: rect(x-0.02,SY+0.45,0.03,SH-0.9,LINE,None,f'stat divider {i}',shp=MSO_SHAPE.RECTANGLE)

# ================= GRID =================
CX=[0.9,12.3,23.7,35.1]; W=10.8; TX=0.4; IW=W-0.8
TOP=7.95; GAP=0.5

# ---- col 1 ----
y=TOP; h=5.6
card(1,'Background and aim',CX[0],y,W,h)
text(CX[0]+TX,y+1.5,IW,2.4,[[R('An echocardiogram confirms structural heart disease, but it is costly and scarce. An ECG costs almost nothing. ',23,True,INK),R('Aim: use the ECG to decide who gets an echo first. A triage step, not a diagnosis.',23)]],'t','text 1')
for i,(t,c) in enumerate([('SHD',RED),('Reduced EF',BLUE),('Valvular',BLUE),('LVH',BLUE)]):
    cwid=2.3; gx=(IW-4*cwid)/3; xx=CX[0]+TX+i*(cwid+gx)
    rect(xx,y+3.65,cwid,0.8,PINK if c==RED else CARD,RED if c==RED else LINE,f'target chip {i+1}',0.2)
    text(xx,y+3.65,cwid,0.8,[{'align':'c','runs':[R(t,21,True,RED if c==RED else INK)]}],'m',f'target label {i+1}')
text(CX[0]+TX,y+4.6,IW,0.9,[[R('Four echo-confirmed targets. Official patient-level split: 72,475 ECGs to train, 5,442 to test.',19,False,MUTE,True)]],'t','data note')

y2=y+h+GAP; h2=7.0
card(2,'Three approaches',CX[0],y2,W,h2)
rows=[('A','Measurements',MUTE,'Logistic regression, XGBoost and SVM on age, sex and ECG-machine measurements.'),
      ('B','Waveform networks',BLUE,'Per-lead 1D CNN, 2D CNN, RNN and a 1D ResNet read the raw 12 × 2,500 signal.'),
      ('C','Data-centric ideas',RED,'ECG images, label cleaning, augmentation and synthetic ECGs (panel 3).')]
for i,(k,t,c,d) in enumerate(rows):
    yy=y2+1.5+i*1.65
    rect(CX[0]+TX,yy,0.9,1.4,c,None,f'approach tag {k}',0.12)
    text(CX[0]+TX,yy,0.9,1.4,[{'align':'c','runs':[R(k,34,True,'FFFFFF')]}],'m',f'approach letter {k}')
    text(CX[0]+TX+1.15,yy-0.02,IW-1.15,0.5,[[R(t,24,True,INK)]],'t',f'approach title {k}')
    text(CX[0]+TX+1.15,yy+0.45,IW-1.15,1.0,[[R(d,20,False,BODY)]],'t',f'approach text {k}')
text(CX[0]+TX,y2+6.4,IW,0.5,[[R('Judged by AUROC and by echoes saved at 90% sensitivity.',19,False,MUTE,True)]],'t','metric note')

y3=y2+h2+GAP; h3=TOP+20.3-y3
card(3,'Ideas built, results pending',CX[0],y3,W,h3)
ideas=[('ECG as a picture','Rendered 12-lead images into a CNN and a fine-tuned ResNet-18.'),
       ('Label cleaning','Confident learning flags likely label errors, then we retrain.'),
       ('Augmentation','Random scaling, noise and circular shifts while training.'),
       ('Synthetic ECGs','A conditional GAN with soft labels adds generated ECGs.')]
tw=(IW-0.3)/2; th=2.05
for i,(t,d) in enumerate(ideas):
    xx=CX[0]+TX+(i%2)*(tw+0.3); yy=y3+1.45+(i//2)*(th+0.2)
    rect(xx,yy,tw,th,CARD,LINE,f'idea card {i+1}',0.08)
    text(xx+0.25,yy+0.2,tw-0.5,0.5,[[R(t,21,True,INK)]],'t',f'idea title {i+1}')
    text(xx+0.25,yy+0.7,tw-0.5,1.3,[[R(d,19,False,BODY)]],'t',f'idea text {i+1}')
text(CX[0]+TX,y3+1.45+2*(th+0.2)+0.05,IW,0.7,[[R('Code is ready; no results are shown until a full GPU run finishes.',19,False,RED,True)]],'t','pending note')

# ---- col 2: jumps ----
y=TOP; h=6.2
card(4,'Jump 1: measurements alone',CX[1],y,W,h)
chart(XL_CHART_TYPE.COLUMN_CLUSTERED,CX[1]+TX,y+1.35,IW,3.5,['SHD','Reduced EF','Valvular','LVH'],
  [('XGBoost',(0.764,0.774,0.760,0.715)),('SVM',(0.742,0.711,0.666,0.629))],[BLUE,MUTE],mn=0.5,mx=0.9,lbl=15,cat_sz=17)
text(CX[1]+TX,y+4.95,IW,1.2,[[R('17 tabular features. At 90% recall XGBoost is right only 61% of the time. ',20),R('Own random split, not the official test split.',20,False,MUTE,True)]],'t','caption 4')

y=y+h+GAP; h=6.9
card(5,'Jump 2: read the raw waveform',CX[1],y,W,h)
cats=['SVM (measurements)','XGBoost (measurements)','2D CNN','RNN (conv + GRU)','1D CNN (per-lead)','1D ResNet (Hayam)']
gf,ch=chart(XL_CHART_TYPE.BAR_CLUSTERED,CX[1]+TX,y+1.3,IW,4.2,cats,[('SHD AUROC',(0.742,0.764,0.826,0.830,0.835,0.844))],[BLUE],mn=0.5,mx=0.9,gap=35,lbl=17,cat_sz=17,legend=False,reverse=True)
se=ch.plots[0].series[0]
for i,c in enumerate([MUTE,MUTE,BLUE,BLUE,BLUE,RED]):
    pt=se.points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb=rgb(c)
text(CX[1]+TX,y+5.55,IW,1.3,[[R('+0.07 AUROC ',20,True,RED),R('from 0.764 to 0.835. Official test split. Filtering each lead on its own fixed an under-fitting first CNN.',20)]],'t','caption 5')

y=y+h+GAP; h=TOP+20.3-y
card(6,'Jump 3: other architectures',CX[1],y,W,h)
chart(XL_CHART_TYPE.COLUMN_CLUSTERED,CX[1]+TX,y+1.35,IW,3.5,['SHD','Reduced EF','Valvular','LVH'],
  [('RNN (conv + GRU)',(0.830,0.895,0.808,0.762)),('1D ResNet (Hayam)',(0.844,0.905,0.828,0.777))],[BLUE,RED],mn=0.5,mx=1.0,lbl=15,cat_sz=17)
text(CX[1]+TX,y+4.95,IW,1.3,[[R('Within 0.01 to 0.02 of the ResNet on every label: the gain comes from the waveform. ',20),R('Autoencoder pre-training did not help (0.71 validation AUROC).',20,False,MUTE,True)]],'t','caption 6')

# ---- col 3: model + results ----
y=TOP; h=5.6
card(7,'A 1D ResNet plus age and sex',CX[2],y,W,h)
bx=CX[2]+TX
def box(x,yy,w,hh,lines,hi=False,name='box'):
    rect(x,yy,w,hh,PINK if hi else CARD,RED if hi else LINE,name,0.10)
    text(x+0.05,yy,w-0.1,hh,[{'align':'c','runs':[R(t,19,hi,RED if hi else INK)]} for t in lines],'m',name+' text')
def arrow(x,yy,w=0.3):
    ln=sp.add_connector(1,I(x),I(yy),I(x+w),I(yy)); ln.line.color.rgb=rgb(MUTE); ln.line.width=Pt(3)
    lnxml=ln.line._get_or_add_ln(); etree.SubElement(lnxml,qn('a:tailEnd'),type='triangle')
box(bx,y+1.5,2.3,1.15,['12-lead ECG','12 × 2,500 samples'],name='in ecg'); arrow(bx+2.35,y+2.08)
box(bx+2.7,y+1.5,2.5,1.15,['1D ResNet','4 residual blocks'],True,'resnet'); arrow(bx+5.25,y+2.08)
box(bx,y+3.0,2.3,0.95,['Age, sex'],name='in age'); arrow(bx+2.35,y+3.48)
box(bx+2.7,y+3.0,2.5,0.95,['Small network','16 units'],name='mlp'); arrow(bx+5.25,y+3.48)
box(bx+5.6,y+1.5,1.5,2.45,['Join','256 + 16'],name='join'); arrow(bx+7.15,y+2.72)
box(bx+7.5,y+1.9,2.4,1.65,['4 risk scores','SHD · EF','valve · LVH'],True,'outputs')
text(bx,y+4.15,IW,1.4,[[R('A residual network [4] that reads the raw signal, averaged over 3 seeds. Baselines: logistic regression and XGBoost on age, sex and 5 ECG-machine measurements.',22)]],'t','caption 7')

y=y+h+GAP; h=7.2
card(8,'Better than the published model',CX[2],y,W,h)
text(bx,y+1.4,3.2,1.2,[[R('0.844',60,True,RED)]],'m','big ours'); text(bx+3.0,y+1.45,1.9,1.1,[[R('Our model',17,True,INK)],[R('SHD AUROC',17,False,INK)]],'m','lbl ours')
text(bx+4.9,y+1.4,3.0,1.2,[[R('0.820',60,True,BLUE)]],'m','big mini'); text(bx+7.9,y+1.45,2.1,1.1,[[R('EchoNext-Mini [2]',17,True,INK)],[R('SHD AUROC',17,False,INK)]],'m','lbl mini')
chart(XL_CHART_TYPE.COLUMN_CLUSTERED,bx,y+2.65,IW,3.3,['SHD','Reduced EF','Valvular','LVH'],
  [('Age, sex (logistic regression)',(0.663,0.642,0.692,0.626)),('ECG measurements (XGBoost)',(0.760,0.790,0.767,0.689)),('ECG waveform (our ResNet)',(0.844,0.905,0.828,0.777))],[GOLD,BLUE,RED],lbl=13,cat_sz=17,gap=45)
text(bx,y+6.0,IW,1.1,[[R('Same split as EchoNext-Mini; LVH 0.777 against its 0.734. Beats the measurements on every label (p < 0.001).',20)]],'t','caption 8')

y=y+h+GAP; h=TOP+20.3-y
card(9,'Fewer unneeded echoes',CX[2],y,W,h)
text(bx,y+1.4,4.6,1.1,[[R('94 to 269',48,True,RED)]],'m','big echoes'); text(bx+4.8,y+1.4,5.2,1.1,[[R('fewer echoes per 1,000 people than the XGBoost baseline',19,False,INK)]],'m','lbl echoes')
chart(XL_CHART_TYPE.BAR_CLUSTERED,bx,y+2.55,IW,h-2.7,['SHD','Reduced EF','Valvular','LVH'],
  [('Our ResNet',(654,399,500,616)),('ECG measurements (XGBoost)',(748,668,655,746))],[RED,BLUE],mn=0,mx=900,unit=300,gap=40,lbl=15,cat_sz=17,reverse=True,fmt='0',axfmt='0')

# ---- col 4: insight + limits ----
y=TOP; h=6.4
card(10,'What the model looks at',CX[3],y,W,h)
sp.add_picture('saliency.png',I(CX[3]+TX),I(y+1.35),I(IW),I(IW*3.8/9.9)).name='saliency figure'
text(CX[3]+TX,y+1.35+IW*3.8/9.9+0.1,IW,1.2,[[R('Average LVH beat (black) and model attribution (red): it peaks on the QRS complex. Leads I and V1 count most.',19)]],'t','caption 10')

y=y+h+GAP; h=7.1
card(11,'Noise, missing leads and attacks',CX[3],y,W,h)
cats=['Clean ECG','Noise (SNR 5 dB)','Baseline wander','Chest leads only','Limb leads only','Lead I only','Attack: 1% of signal','Attack: 2% of signal','Attack: 5% of signal']
vals=(0.815,0.804,0.794,0.768,0.760,0.684,0.717,0.611,0.373)
gf,ch=chart(XL_CHART_TYPE.BAR_CLUSTERED,CX[3]+TX,y+1.3,IW,4.8,cats,[('Mean AUROC',vals)],[BLUE],mn=0,mx=1.0,unit=0.25,gap=30,lbl=16,cat_sz=16,legend=False,reverse=True,axfmt='0.00')
se=ch.plots[0].series[0]
for i in range(6,9):
    pt=se.points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb=rgb(RED)
text(CX[3]+TX,y+6.15,IW,0.9,[[R('Blue: everyday damage. Red: adversarial attack. A 2% change drops AUROC to 0.61.',19)]],'t','caption 11')

y=y+h+GAP; h=TOP+20.3-y
card(12,'Limitations',CX[3],y,W,h)
lims=['A targeted 2% change of the signal fools the model.',
      'Tested only on EchoNext: each clinic must set its own threshold.',
      'Everyone was already referred for an echo, so SHD is far more common (42.6%) than in screening.',
      'Image, label-cleaning, augmentation and GAN ideas are still untested.']
rowh=(h-1.7)/4
for i,t in enumerate(lims):
    yy=y+1.55+i*rowh
    rect(CX[3]+TX,yy+0.1,0.26,0.26,RED,None,f'limit dot {i+1}',shp=MSO_SHAPE.OVAL)
    text(CX[3]+TX+0.55,yy,IW-0.55,rowh-0.1,[[R(t,22)]],'t',f'limit {i+1}')

# ================= TAKE-HOME BAND =================
BY=28.7; BH=3.75
rect(0.9,BY,45.0,BH,INK,None,'take-home band',0.05,shd=True)
text(1.5,BY+0.45,6.6,1.6,[[R('Take-home',42,True,'FFFFFF',font='Cambria')],[R('messages',42,True,'FFFFFF',font='Cambria')]],'t','take-home title')
msgs=['A small 1D ResNet reads structural heart disease from a 10-second ECG better than the published EchoNext-Mini.',
      'Used as a filter before echocardiography, it would avoid many unneeded echoes.',
      'It is easy to fool and has only been tested on EchoNext data, so each clinic would need to set its own threshold.']
mx0=8.6; mw=(45.9-0.6-mx0)/3
for i,m in enumerate(msgs):
    x=mx0+i*mw
    rect(x,BY+0.5,0.7,0.7,INK,'F6B8CB','take badge %d'%(i+1),shp=MSO_SHAPE.OVAL,lw=19050)
    text(x,BY+0.5,0.7,0.7,[{'align':'c','runs':[R(str(i+1),22,True,'FFFFFF')]}],'m','take num %d'%(i+1))
    text(x+0.95,BY+0.38,mw-1.3,1.9,[[R(m,25,False,'FFFFFF')]],'t','take text %d'%(i+1))
text(1.5,BY+2.35,43.8,0.6,[[R('Ethics: de-identified data used under the PhysioNet data use agreement. The score orders the echo queue and does not diagnose; a clinician decides. Race and ethnicity were not tested.',20,False,'C9CED6',True)]],'t','ethics')
text(1.5,BY+3.05,43.8,0.55,[[R('[1] P. Elias, J. Finer. EchoNext (v1.1.1). PhysioNet, 2026.   [2] J. W. Hughes et al. EchoNext-Mini. NEJM AI 3(5), 2026.   [3] T. J. Poterucha et al. Nature 644:221–230, 2025.   [4] K. He et al. Deep residual learning. CVPR, 2016.',16,False,'A9B0BA')]],'t','references')

prs.save(OUT); print('saved')
