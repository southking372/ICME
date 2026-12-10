import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Circle
import numpy as np
from pathlib import Path
O=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','pdf.fonttype':42})
ink='#20354A';blue='#3278A5';teal='#238C85';purple='#8061AA';orange='#D28A39'
def canvas(w,h):
 f,a=plt.subplots(figsize=(w,h));a.set(xlim=(0,w),ylim=(0,h));a.axis('off');f.subplots_adjust(0,0,1,1);return f,a
def txt(a,x,y,s,size=10,color=ink,ha='center',weight='normal'):
 a.text(x,y,s,fontsize=size,color=color,ha=ha,va='center',fontweight=weight,linespacing=1.55)
def box(a,x,y,w,h,title,sub='',c=blue):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.10',ec=c,fc=c+'10',lw=1.2))
 txt(a,x+w/2,y+h*.65 if sub else y+h/2,title,10.5,c,weight='bold')
 if sub:txt(a,x+w/2,y+h*.28,sub,8.1)
def arrow(a,x,y,xx,yy,c=ink):a.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=12,lw=1.3,color=c))
def pose(a,x,y,scale=1,c=blue):
 pts=np.array([[0,.9],[0,.55],[0,0],[-.33,.27],[-.55,.58],[.33,.27],[.55,.65],[-.24,-.45],[-.3,-.9],[.24,-.45],[.35,-.85]])*scale+[x,y]
 for i,j in [(0,1),(1,2),(1,3),(3,4),(1,5),(5,6),(2,7),(7,8),(2,9),(9,10)]:a.plot(*pts[[i,j]].T,color=c,lw=2,solid_capstyle='round')
 for p in pts:a.add_patch(Circle(p,.035*scale,color=c))
def save(f,n):
 for ext in ('svg','pdf','png'):f.savefig(O/(n+'.'+ext),dpi=400,facecolor='white')
 plt.close(f)
f,a=canvas(14,5.2)
txt(a,.4,4.82,'ONE MOTION CLIP, THREE COMPLEMENTARY VIEWS',15,ha='left',weight='bold')
for i in range(3):pose(a,.7+i*.45,2.55,.65,c=[blue,'#729AB5','#AEC3D1'][i])
txt(a,1.13,1.45,'3D body motion',11,weight='bold');txt(a,1.13,1.02,'BERD emotion recognition',8.5)
box(a,2.45,3.45,3.05,.85,'Spatial structure','Skeleton encoder',blue)
box(a,2.45,2.13,3.05,.85,'Measured dynamics','61-channel TSTM + temporal CNN',teal)
box(a,2.45,.81,3.05,.85,'Language-aligned motion','Chronos + projector + Qwen3-4B',purple)
for y in (3.87,2.55,1.23):arrow(a,1.9,2.55,2.36,y)
for y in (3.87,2.55,1.23):arrow(a,5.58,y,6.35,2.55)
box(a,6.45,1.7,2.15,1.7,'Feature fusion','Frozen branch features\nTrainable projections + MLP',orange)
arrow(a,8.68,2.55,9.23,2.55)
box(a,9.33,1.78,2.1,1.54,'Emotion prediction','7 body-emotion classes',blue)
# Motion traces are illustrations, not experimental data.
for k in range(3):
 x=np.linspace(11.95,13.55,100);v=np.sin(np.linspace(0,6,100)+k*.8)*.09
 a.plot(x,2.9-k*.3+v,color=[blue,teal,purple][k],lw=1.7)
txt(a,12.75,1.67,'Complementary\nrepresentations',9)
txt(a,7,.29,'Sensor-language alignment learns a motion representation; downstream fusion uses features, not generated descriptions.',9)
save(f,'teaser')
f,a=canvas(15,9.1)
txt(a,.45,8.73,'TRAINING AND INFERENCE OVERVIEW',16,ha='left',weight='bold')
# Three panels: distinct optimization stages.
for y,h in [(5.72,2.55),(3.12,2.24),(.63,2.13)]:
 a.add_patch(FancyBboxPatch((.32,y),14.36,h,boxstyle='round,pad=.02,rounding_size=.12',fc='#FAFBFD',ec='#D9E1E8',lw=1))
txt(a,.57,7.95,'A  SENSOR–LANGUAGE ALIGNMENT',11,ha='left',weight='bold')
box(a,.65,6.48,2.18,.93,'Single-channel segment','5–50 points',teal)
box(a,3.32,6.48,1.85,.93,'Chronos','FROZEN · 1024-D',teal)
box(a,5.67,6.48,2.1,.93,'Projector','TRAIN · 1024 → 2560',orange)
box(a,8.27,6.48,2.05,.93,'Qwen3-4B','FROZEN · 36 layers',purple)
box(a,10.82,6.48,3.06,.93,'Answer-token CE','Analysis + summary QA',blue)
for x,xx in [(2.9,3.24),(5.24,5.59),(7.84,8.19),(10.39,10.74)]:arrow(a,x,6.94,xx,6.94)
txt(a,7.35,6.03,'Train projector + channel boundaries  |  100k analysis + 100k summary  |  No emotion labels',9)
txt(a,.57,5.03,'B  TASK-AWARE ADAPTATION',11,ha='left',weight='bold')
box(a,.65,3.82,2.18,.9,'Full motion clip','50 points × 61 channels',teal)
box(a,3.32,3.82,1.85,.9,'Chronos','FROZEN',teal)
box(a,5.67,3.82,2.1,.9,'Aligned projector','TRAIN',orange)
box(a,8.27,3.82,2.05,.9,'Qwen3-4B','FROZEN',purple)
box(a,10.82,3.82,3.06,.9,'Linear classifier','TRAIN · 2560 → 7 · CE',blue)
for x,xx in [(2.9,3.24),(5.24,5.59),(7.84,8.19),(10.39,10.74)]:arrow(a,x,4.27,xx,4.27)
txt(a,7.35,3.39,'One clip, one input  |  Context limit 8192  |  Boundaries frozen  |  Last valid token → classifier',9)
txt(a,.57,2.43,'C  FROZEN THREE-BRANCH FUSION',11,ha='left',weight='bold')
for x,w,t,s,c in [( .65,2.55,'Skeleton features','960-D / 256-D',blue),(3.65,2.55,'TSTM-CNN features','96-D · w48do',teal),(6.65,2.55,'Qwen features','2560-D · selected L27',purple)]:
 box(a,x,1.20,w,.82,t,s,c)
 arrow(a,x+w+.03,1.61,x+w+.39,1.61)
box(a,9.66,1.14,2.03,.94,'3 projections','Each → 128-D',orange)
arrow(a,11.77,1.61,12.13,1.61)
box(a,12.21,1.14,1.88,.94,'Fusion MLP','384 → 256 → 7',blue)
# Correct branch routing: separate features enter projections, not each other.
# Erase inter-feature arrows and replace with three independent routes into the projection block.
for x in (3.23,6.23):a.add_patch(plt.Rectangle((x,1.35),.39,.5,color='#FAFBFD',zorder=4))
for x,y in [(1.925,1.20),(4.925,1.20)]:
 a.plot([x,x,9.4,9.4],[y,.97,.97,1.31],color=ink,lw=1)
arrow(a,9.4,1.31,9.62,1.45)
txt(a,7.35,.81,'Frozen cached inputs  |  Train projections + fusion MLP only  |  L24 / L27 / L32 / L36 probe; VAL selects L27',8.5)
txt(a,7.5,.25,'A → B transfers aligned adapter weights. B → C extracts last-valid-token states; skeleton/CNN caches are supplied separately.',8.5)
save(f,'architecture')
