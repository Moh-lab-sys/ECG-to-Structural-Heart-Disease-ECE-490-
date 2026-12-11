import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams['font.family']=['Carlito','Lato','DejaVu Sans']
RED='#A6284F'; BLUE='#1A7DBF'; INK='#1E2229'; MUTE='#5B6270'
t=np.linspace(0,0.9,1800)
g=lambda m,s,a:a*np.exp(-0.5*((t-m)/s)**2)
y=g(.16,.028,.16)+g(.265,.009,-.12)+g(.30,.011,1.0)+g(.335,.011,-.28)+g(.52,.055,.30)
fig=plt.figure(figsize=(11.4,2.65),dpi=300); ax=fig.add_axes([0.01,0.02,0.98,0.96])
ax.set_xlim(-0.02,0.80); ax.set_ylim(-1.85,1.45); ax.axis('off')
# ECG paper grid
for x in np.arange(0,0.80,0.04): ax.axvline(x,color='#F1D5DD',lw=0.6,zorder=0)
for x in np.arange(0,0.80,0.2): ax.axvline(x,color='#E3AEBD',lw=0.9,zorder=0)
for v in np.arange(-1.8,1.4,0.2): ax.axhline(v,color='#F1D5DD',lw=0.6,zorder=0)
ax.plot(t,y,color=RED,lw=4.2,zorder=3,solid_capstyle='round')
ax.plot([-0.02,0],[0,0],color=RED,lw=4.2); 
def lab(x,yy,s,c=INK,ha='center'): ax.text(x,yy,s,color=c,fontsize=22,fontweight='bold',ha=ha,va='center',zorder=5)
lab(.16,.42,'P wave'); lab(.30,1.22,'QRS complex'); lab(.52,.58,'T wave')
def br(x0,x1,yy,txt):
    ax.plot([x0,x0,x1,x1],[yy+.09,yy,yy,yy+.09],color=BLUE,lw=3.2,zorder=4,solid_joinstyle='miter')
    ax.text((x0+x1)/2,yy-.24,txt,color=BLUE,fontsize=21,fontweight='bold',ha='center',va='center',zorder=5)
br(.105,.250,-.42,'PR interval'); br(.250,.360,-.42,'QRS duration')
br(.250,.700,-1.18,'QT interval')
fig.savefig('beat.png',facecolor='white'); 
