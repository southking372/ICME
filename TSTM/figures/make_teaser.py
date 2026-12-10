"""Publication vector teaser; all motion and curves are schematic, not measurements."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT=Path(__file__).parent
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(16,5.2))
fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(0,160),ylim=(0,52)); ax.axis('off')
ink='#192B40'; muted='#64758A'; blue='#356BB2'; teal='#148A86'; amber='#BD7831'
def txt(x,y,s,size=10,c=ink,weight='normal',**kw):
    return ax.text(x,y,s,fontsize=size,color=c,weight=weight,va='center',**kw)
def box(x,y,w,h,fc,ec='none',r=1.2,lw=.8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=fc,edgecolor=ec,linewidth=lw))
def arrow(x,y,X,Y,c=muted,lw=1.5,style='-|>'):
    ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle=style,mutation_scale=12,color=c,linewidth=lw))
txt(4,48,'TSTM',22,weight='bold')
txt(20,48,'Motion made readable, measurable, and traceable',17)
ax.plot([4,156],[44.5,44.5],color='#DCE3EB',lw=.9)
for x,n,t in [(4,'01','Observe motion'),(42,'02','Build aligned representations'),(119,'03','Recognize emotion')]:
    txt(x,41,n,10,teal,'bold');txt(x+4.3,41,t,12,ink,'bold')

# Left: three illustrative poses of the same skeleton.
box(4,12,33,26,'#F4F7FB')
edges=[(0,1),(1,2),(2,3),(1,4),(4,5),(5,6),(1,7),(7,8),(8,9),(3,10),(10,11),(3,12),(12,13)]
for i,x in enumerate([10,20,30]):
    raise_=i*1.5
    p=np.array([[0,6],[0,4.7],[0,2.9],[0,1.6],[-1.6,4.4],[-2.7,3.1+raise_],[-3.1,1.9+2*raise_],
                [1.6,4.4],[2.7,3.1+raise_],[3.1,1.9+2*raise_],[-1,0],[-1.2,-2.3],[1,0],[1.2,-2.3]])
    p[:,0]+=x;p[:,1]=p[:,1]*1.45+23
    c=[blue,'#478EA8',teal][i]
    for a,b in edges:ax.plot(p[[a,b],0],p[[a,b],1],color=c,lw=2,solid_capstyle='round')
    ax.scatter(p[1:,0],p[1:,1],s=9,color=c,zorder=3)
    ax.add_patch(plt.Circle(p[0],.68,fill=False,color=c,lw=1.8))
arrow(9,16,32,16,blue,lw=1)
txt(20.5,13.8,'time',8,muted,ha='center')
txt(4,9,'3D skeleton sequence',11,weight='bold')
txt(4,6.4,'BERD CSV / KDAE BVH',9,muted)
arrow(37.6,26,41,26)

ax.plot([36,39.5,39.5,117.5,117.5],[35,35,39.2,39.2,33.3],color=blue,lw=1.1)
arrow(117.5,33.3,119.7,33.3,blue,1.1)
# Middle: parallel aligned renderings of shared evidence.
rows=[(29.2,9.2,blue,'L1  Qualitative language'),(18.5,9.2,amber,'L2  Language + measurements'),(5.3,11.7,teal,'L3  Numerical time series')]
for y,h,c,t in rows:
    box(42,y,71,h,'#FFFFFF','#DDE4EB')
    box(42,y,1,h,c,r=.3)
    txt(44.4,y+h-2,t,10,c,'bold')
txt(44.4,32,'The wrists move upward.',11)
txt(44.4,21.3,'The wrists move upward (h_end > h_start).',11)
# actual channel agnostic schematic traces
xx=np.linspace(66,108,120)
for j,c in enumerate([teal,blue,amber]):
    yy=7.9+j*1.12+.65*np.sin(np.linspace(0,5,120)+j*.9)
    ax.plot(xx,yy,c=c,lw=1.15)
for x in [74,83,92,101]:ax.plot([x,x],[6.9,11.5],c='#E0E8ED',lw=.6,zorder=0)
txt(44.4,9,'61 channels',9,teal)
txt(44.4,6.8,'0.1 s slots + masks',8,muted)
txt(110,6.8,'t',8,muted)
txt(77.5,3.2,'Shared events • aligned intervals • source-frame evidence',8.5,muted,ha='center')
arrow(115.5,10.5,115.5,35.5,teal,1,style='<->')

# Right: exact feature-level use of CNN with a base branch.
box(120,29.5,35,7.5,'#F0F4FA')
txt(137.5,34.1,'Skeleton backbone',10,blue,'bold',ha='center')
txt(137.5,31.3,'Base features',8.5,muted,ha='center')
box(120,18.7,35,7.5,'#EDF7F5')
txt(137.5,23.3,'Temporal CNN',10,teal,'bold',ha='center')
txt(137.5,20.5,'TSTM numerical features',8.5,muted,ha='center')
arrow(116.5,10.8,119.6,21.5,teal)
ax.plot([155.2,157,157,152],[33.2,33.2,16.6,16.6],color=blue,lw=1.5)
arrow(152,16.6,152,15.6,blue)
arrow(143.5,18.5,143.5,15.8,teal)
box(120,10,35,5.5,'#F4F2F8')
txt(137.5,12.75,'Concatenate + classifier',10,ink,'bold',ha='center')
arrow(137.5,9.8,137.5,6.7)
txt(137.5,4.7,'Emotion prediction',11,weight='bold',ha='center')
for ext in ['svg','pdf','png']:
    fig.savefig(OUT/f'TSTM_teaser.{ext}',dpi=400,facecolor='white')
plt.close(fig)
(OUT/'TSTM_teaser_caption.txt').write_text('TSTM converts a 3D skeleton sequence into three time-aligned representations: qualitative language, language with measurements, and numerical time series with validity masks. Shared events and source-frame evidence connect the representations. The numerical representation complements a skeleton backbone through temporal CNN features and feature-level fusion for emotion recognition. Poses, traces, and the measurement placeholder are schematic illustrations, not measured results.\n',encoding='utf-8')
