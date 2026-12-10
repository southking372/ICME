"""Static, source-pinned figures for the Qwen3-4B BERD technical report."""
from pathlib import Path
import hashlib
import json
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence'
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
AUDIT_PATH = EVIDENCE / 'results_audit.json'
AUDIT = json.loads(AUDIT_PATH.read_text(encoding='utf8'))
ROWS_PATH = EVIDENCE / 'probe_rows.json'
ROWS = json.loads(ROWS_PATH.read_text(encoding='utf8'))
STAGE1_PATH = EVIDENCE / 'stage1_results.json'
STAGE2_PATH = EVIDENCE / 'stage2_results.json'
STAGE1 = json.loads(STAGE1_PATH.read_text(encoding='utf8'))
STAGE2 = json.loads(STAGE2_PATH.read_text(encoding='utf8'))
BONES = ['region-aware', 'stgcn-official', 'sstgcn-2s']
LAYERS = ['L24', 'L27', 'L32', 'L36']
COLORS = dict(zip(LAYERS, ['#3b82b7', '#8f3b94', '#e38b2c', '#288d78']))
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
    'axes.titlesize':11, 'axes.labelsize':10, 'legend.fontsize':9,
    'axes.spines.top':False, 'axes.spines.right':False, 'svg.fonttype':'none',
    'figure.facecolor':'white', 'axes.grid':True, 'grid.alpha':.18,
    'savefig.facecolor':'white'})
MANIFEST = {'scope':'Qwen3-4B only in main_* figures; discussion_only_* confined to final chapter',
            'sources':{}, 'figures':[],
            'original_sources':json.loads((EVIDENCE/'source_manifest.json').read_text(encoding='utf-8-sig'))}

# Fail rather than silently plot changed evidence after relocation.
for source in MANIFEST['original_sources']:
    source_path = EVIDENCE / source['file']
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != source['sha256']:
        raise ValueError('Evidence SHA256 mismatch: ' + source['file'])

def portable(path):
    return Path(path).relative_to(ROOT).as_posix()

def pin(path):
    path=Path(path)
    MANIFEST['sources'][portable(path)] = hashlib.sha256(path.read_bytes()).hexdigest()

def save(fig, name, caption, sources, notes=''):
    paths=[]
    for ext in ['png','svg']:
        file=OUT/(name+'.'+ext)
        fig.savefig(file,dpi=240,bbox_inches='tight')
        paths.append(portable(file))
    plt.close(fig)
    for path in sources:pin(path)
    MANIFEST['figures'].append(dict(id=name,files=paths,caption=caption,notes=notes,
                                     source_files=[portable(p) for p in sources]))

def integer_epochs(ax):
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel('Epoch')

# 1: stage 1 objective curves.
s1=STAGE1['history'];x=np.array([h['epoch'] for h in s1])
fig,ax=plt.subplots(figsize=(8.1,4.1),layout='constrained')
ax.plot(x,[h['train_loss'] for h in s1],'-o',color='#555b66',label='Train: mean microbatch answer CE')
ax.plot(x,[h['validation']['by_task']['analysis']['loss'] for h in s1],'-o',label='VAL analysis token CE',color='#3b82b7')
ax.plot(x,[h['validation']['by_task']['summary']['loss'] for h in s1],'-o',label='VAL summary token CE',color='#e38b2c')
ax.plot(x,[h['validation']['task_macro_loss'] for h in s1],'-s',lw=2.2,color='#8f3b94',label='VAL task-macro CE (selection)')
ax.scatter([8],[s1[-1]['validation']['task_macro_loss']],s=115,facecolors='none',edgecolors='#8f3b94',zorder=5)
ax.set(title='Qwen3-4B BERD | Stage 1 alignment',ylabel='Answer cross-entropy (lower is better)')
integer_epochs(ax);ax.legend(loc='upper right')
save(fig,'main_01_stage1_learning',
     'Stage1逐轮训练及验证答案CE。训练值为microbatch loss平均，验证分别按答案token汇总；task-macro是两类token CE的等权平均，不能将训练/验证的差额直接解释为泛化间隙。选择第8轮。',
     [STAGE1_PATH], 'One upstream seed (42); no uncertainty band.')

# 2: small fixed validation diagnostic subset, not the full QA validation pool.
fig,axes=plt.subplots(1,2,figsize=(10.5,3.8),sharey=True,layout='constrained')
for ax,task in zip(axes,['analysis','summary']):
    d=[h['validation']['sensor_check'][task] for h in s1]
    ax.plot(x,[r['clean_loss'] for r in d],'-o',color='#288d78',label='Sensor input present')
    ax.plot(x,[r['masked_loss'] for r in d],'-s',color='#bd4b40',label='All sensor observations masked')
    ax.set(title=task.capitalize()+' | fixed 64 validation QA',yscale='log')
    integer_epochs(ax);ax.legend(loc='best')
axes[0].set_ylabel('Answer token CE (log scale)')
fig.suptitle('Qwen3-4B | Sensor-dependence diagnostic',fontsize=13)
save(fig,'main_02_sensor_masking',
     '每类固定64条验证QA的正常输入与遮蔽全部数值观测后的答案token CE；纵轴为对数。遮蔽导致loss增加，支持模型利用传感器输入，但不能证明因果情绪推理或语义忠实性。',
     [STAGE1_PATH], 'These 64-QA clean losses are not the full 3,000-QA per-task validation losses. No model selection uses this diagnostic.')

# 3: stage 2 training and validation use separate panels and units.
s2=STAGE2['history'];x2=np.array([h['epoch'] for h in s2])
fig,axes=plt.subplots(1,2,figsize=(10.7,3.8),layout='constrained')
axes[0].plot(x2,[h['train_loss'] for h in s2],'-o',color='#3b82b7')
axes[0].set(title='Training objective',ylabel='Weighted classification CE')
axes[1].plot(x2,[100*h['validation']['accuracy'] for h in s2],'-o',label='VAL accuracy',color='#288d78')
axes[1].plot(x2,[100*h['validation']['macro_f1'] for h in s2],'-s',label='VAL macro-F1 (selection)',color='#8f3b94')
for ax in axes:
    ax.axvline(9,color='#555b66',ls='--',alpha=.7,label='Selected epoch 9' if ax is axes[0] else None)
    integer_epochs(ax)
axes[0].legend(loc='upper right');axes[1].set(title='Held-out validation subjects',ylabel='Score (%)');axes[1].legend(loc='lower right')
axes[1].annotate('Selected: 45.19% F1',xy=(9,45.193750859866716),xytext=(5.3,49.5),arrowprops=dict(arrowstyle='->',color='#8f3b94'),color='#8f3b94')
axes[1].set_ylim(0,54)
fig.suptitle('Qwen3-4B BERD | Stage 2 full-clip classification',fontsize=13)
save(fig,'main_03_stage2_learning',
     'Stage2完整50点片段分类。训练loss与验证指标分面显示；最佳checkpoint由第9轮VAL macro-F1选中，第10轮训练loss下降而VAL F1回落。此图没有stage2独立TEST指标。',
     [STAGE2_PATH], 'Single upstream seed; 3,080 training clips and 280 validation clips. Loss weights are inverse-frequency but equal on this balanced training split.')

# 4: display all 9 validation outcomes used per layer, not a hidden best seed.
fig,ax=plt.subplots(figsize=(8.4,4.4),layout='constrained')
markers=['o','s','^']
means=[]
for i,l in enumerate(LAYERS):
    vals=[]
    for bi,bone in enumerate(BONES):
        rr=sorted([r for r in ROWS if r['job']['layer']==l and r['job']['bone']==bone and r['job']['seed'] in [42,43,44]],key=lambda r:r['job']['seed'])
        y=[100*r['val_selected_validation']['macro_f1'] for r in rr];vals+=y
        offset=np.array([-.07,0,.07])+(bi-1)*.18
        ax.scatter(i+offset,y,color=COLORS[l],marker=markers[bi],s=42,alpha=.72,
                   label=bone if i==0 else None)
    mean=np.mean(vals);means.append(mean)
    ax.plot([i-.34,i+.34],[mean,mean],color=COLORS[l],lw=3.5)
    ax.text(i,66.2,f'{mean:.2f}%',ha='center',fontweight='bold',color=COLORS[l])
ax.set_xticks(range(4),['L24','L27\nselected','L32','L36'])
ax.set(ylabel='VAL macro-F1 (%)',title='Layer selection | 3 backbones × seeds 42–44 per layer')
ax.legend(title='Frozen backbone features',loc='lower left',ncol=3)
ax.set_xlim(-.6,3.6);ax.set_ylim(min(100*r['val_selected_validation']['macro_f1'] for r in ROWS)-2,68)
save(fig,'main_04_layer_selection',
     '每层9个选层用验证结果：3种冻结骨架×种子42–44。点形区分骨架，横线为9项等权均值；L27均值60.21%最高。不是TEST结果，点也不是独立数据划分。',
     [ROWS_PATH,AUDIT_PATH], 'No error bars: all nine validation outcomes are shown. Fusion training seeds 45–51 do not participate in layer selection.')

# 5: mean ± sample SD over ten paired head seeds; all 12 groups, full 60 epochs.
fig,axes=plt.subplots(3,2,figsize=(12,10.2),sharex=True,sharey=True,layout='constrained')
for bi,bone in enumerate(BONES):
    for col,(metric,title) in enumerate([('validation_f1','VAL'),('test_f1_diagnostic','TEST — diagnostic trajectory')]):
        ax=axes[bi,col]
        for l in LAYERS:
            curve=AUDIT['fusion']['groups'][bone+'/'+l]['curve_by_epoch']
            ex=np.array([r['epoch'] for r in curve]);mean=np.array([r[metric]['mean']*100 for r in curve]);sd=np.array([r[metric]['sample_std']*100 for r in curve])
            ax.plot(ex,mean,lw=1.6 if l!='L27' else 2.1,label=l,color=COLORS[l])
            ax.fill_between(ex,mean-sd,mean+sd,color=COLORS[l],alpha=.10,lw=0)
        ax.set_title(bone+' | '+title)
        if col==0:ax.set_ylabel('Macro-F1 (%)')
        if bi==2:integer_epochs(ax)
axes[0,0].legend(ncol=4,loc='lower right');fig.suptitle('Qwen3-4B frozen fusion heads | Mean ± sample SD, 10 seeds',fontsize=14)
save(fig,'main_05_fusion_trajectories',
     '12组融合头的完整60轮轨迹。左列VAL、右列TEST；曲线为种子42–51的逐轮均值，阴影为样本标准差（ddof=1），不是置信区间。TEST轨迹仅作诊断，不用于选层或选轮。',
     [ROWS_PATH,AUDIT_PATH], 'The epoch-wise mean TEST trajectory is not the same as the mean TEST score at each seed’s individually VAL-selected epoch.')

# 6: final table estimands, not epoch-wise means and not oracle peaks.
fig,axes=plt.subplots(1,3,figsize=(11.4,4.2),sharey=True,layout='constrained')
for ax,bone in zip(axes,BONES):
    for i,l in enumerate(LAYERS):
        stat=AUDIT['fusion']['groups'][bone+'/'+l]['test_f1']
        ax.errorbar(i,100*stat['mean'],yerr=100*stat['sample_std'],fmt='o',markersize=8 if l=='L27' else 6,
                    color=COLORS[l],capsize=5,elinewidth=1.5)
        ax.text(i,100*(stat['mean']+stat['sample_std'])+.18,f"{100*stat['mean']:.2f}",ha='center',fontsize=9,color=COLORS[l])
    ax.set_title(bone);ax.set_xticks(range(4),LAYERS);ax.set_xlim(-.5,3.5)
axes[0].set_ylabel('VAL-selected TEST macro-F1 (%)')
fig.suptitle('Qwen3-4B | Final TEST mean ± sample SD over 10 fusion-head seeds',fontsize=13)
save(fig,'main_06_final_test',
     '每层、每骨架10个融合头种子的VAL选轮后TEST macro-F1均值；误差条为样本标准差（ddof=1）。L27为验证选中层，不能根据此TEST图改选层。',
     [ROWS_PATH,AUDIT_PATH], 'Error bars describe seed variability on one fixed subject split, not uncertainty over unseen subject populations.')

# Final-chapter-only comparison. Never cite as a one-factor causal ablation.
old_path=EVIDENCE/'discussion_old_qwen35_l24_rows.json'
small_path=EVIDENCE/'discussion_qwen3_06b_summary.json'
old=json.loads(old_path.read_text(encoding='utf8'));small=json.loads(small_path.read_text(encoding='utf8'))
fig,axes=plt.subplots(1,3,figsize=(11.6,4.2),sharey=True,layout='constrained')
labels=['Qwen3.5-4B\nL24, windows','Qwen3-4B\nL27, full clip','Qwen3-0.6B\nL19, full clip']
for ax,bone in zip(axes,BONES):
    ov=[r['val_selected_test']['macro_f1'] for r in old if r['job']['bone']==bone]
    stats=[(statistics.mean(ov),statistics.stdev(ov)),
           (AUDIT['fusion']['groups'][bone+'/L27']['test_f1']['mean'],AUDIT['fusion']['groups'][bone+'/L27']['test_f1']['sample_std']),
           (small['groups'][bone+'/L19']['mean_test'],small['groups'][bone+'/L19']['std_test'])]
    for i,((mean,sd),color) in enumerate(zip(stats,['#555b66','#8f3b94','#3b82b7'])):
        ax.errorbar(i,100*mean,yerr=100*sd,fmt='o',color=color,capsize=5,markersize=7)
        ax.text(i,100*(mean+sd)+.18,f'{100*mean:.2f}',ha='center',fontsize=9)
    ax.set_xticks(range(3),labels,fontsize=8);ax.set_title(bone);ax.set_xlim(-.4,2.4)
axes[0].set_ylabel('VAL-selected TEST macro-F1 (%)')
fig.suptitle('Discussion only | Different backbones and training protocols',fontsize=13)
save(fig,'discussion_only_07_cross_model',
     '仅最后讨论章：旧Qwen3.5-4B L24、新Qwen3-4B L27及Qwen3-0.6B L19的VAL选轮后TEST均值±样本标准差（各10融合种子）。同时改变模型、alignment配方、窗口与更新预算，不能归因于单一因素。',
     [old_path,small_path,AUDIT_PATH], 'Selection scope also differs: old layer selection used BERD+KDAE; newer selections use BERD only. These are not matched one-factor ablations.')

(OUT/'plot_manifest.json').write_text(json.dumps(MANIFEST,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({'figures':len(MANIFEST['figures']),'output':str(OUT)},ensure_ascii=False))
