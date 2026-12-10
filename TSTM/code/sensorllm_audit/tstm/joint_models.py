"""Trainable skeleton/TSTM CNN/Qwen-mean feature concatenation models.

Qwen vectors are fixed inputs; every included skeleton/CNN branch is trainable.
No probabilities are mixed in fusion arms. Native skeleton baselines retain
their upstream classifier and two-stream output convention.
"""
from pathlib import Path
import importlib.util
import sys
import torch
from torch import nn


def load_bone_source(root):
    root=Path(root).resolve()
    key='_joint_skeleton_source'
    if key not in sys.modules:
        sys.path.insert(0,str(root))
        spec=importlib.util.spec_from_file_location(key,root/'models.py')
        module=importlib.util.module_from_spec(spec);sys.modules[key]=module
        spec.loader.exec_module(module)
    module=sys.modules[key]
    if Path(module.__file__).resolve()!=root/'models.py':
        raise ValueError('Cannot mix different skeleton source roots in one process')
    return module


def native_logits(output):
    if isinstance(output,dict):
        x=output['logits']
        return x.clamp_min(1e-30).log() if 'stream_logits' in output else x
    return output[0] if isinstance(output,(tuple,list)) else output


class SkeletonFeatures(nn.Module):
    def __init__(self,model_name,num_nodes,dataset,bone_root,features_only):
        super().__init__();self.name=model_name;self.features_only=features_only
        self.network=load_bone_source(bone_root).build_model(model_name,dict(num_nodes=num_nodes,frames=64,dataset=dataset))
        if features_only:
            if model_name=='region-aware':
                self.dim=self.network.fc.in_features;self.network.fc=nn.Identity()
            elif model_name=='stgcn-official':
                self.dim=self.network.network.fcn.in_channels;self.network.network.fcn=nn.Identity()
            elif model_name=='sstgcn-2s':
                self.dim=self.network.joint_stream.fcn.in_features+self.network.bone_stream.fcn.in_features
                self.network.joint_stream.fcn=nn.Identity();self.network.bone_stream.fcn=nn.Identity()
            else:raise ValueError(model_name)
    def forward(self,x):
        if not self.features_only:return native_logits(self.network(x))
        if self.name=='region-aware':return self.network(x)['features']
        if self.name=='stgcn-official':return self.network(x).flatten(1)
        joint=self.network.joint_stream(x)[1]
        bone=self.network.bone_stream(x-x.index_select(-1,self.network.parents))[1]
        return torch.cat((joint,bone),1)


class MotionFeatures(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=config;w=config['width'];k=config['kernel']
        self.layers=nn.ModuleList([nn.Conv1d(61 if i==0 else w,w,k,padding=d*(k//2),dilation=d,bias=False) for i,d in enumerate(config['dilation'])])
        self.dropout=nn.Dropout(config['dropout']);self.dim=w*(8 if config['thirds'] else 2)
    def forward(self,x,mask):
        h=x.transpose(1,2);valid=mask[:,None,:]
        for layer in self.layers:h=layer(h).relu()*valid
        def pool(section):
            return [(h*section).sum(2)/section.sum(2).clamp_min(1),h.masked_fill(~section,0).amax(2)]
        vectors=pool(valid)
        if self.config['thirds']:
            slots=3*torch.arange(mask.shape[1],device=x.device)[None,None,:]//valid.sum(2,keepdim=True).clamp_min(1)
            for i in range(3):vectors+=pool(valid&(slots==i))
        return self.dropout(torch.cat(vectors,1))


class JointClassifier(nn.Module):
    def __init__(self,model_name,arm,cnn_config,num_nodes,dataset,bone_root):
        super().__init__()
        if arm not in ('skeleton','skeleton_cnn','skeleton_cnn_qwen'):raise ValueError(arm)
        self.arm=arm;self.cnn_config=cnn_config
        self.skeleton_encoder=SkeletonFeatures(model_name,num_nodes,dataset,bone_root,arm!='skeleton')
        if arm!='skeleton':
            self.cnn_encoder=MotionFeatures(cnn_config)
            def project(dim):return nn.Sequential(nn.Linear(dim,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.3))
            self.skeleton_projection=project(self.skeleton_encoder.dim)
            self.cnn_projection=project(self.cnn_encoder.dim)
            if arm=='skeleton_cnn_qwen':
                self.qwen_projection=nn.Sequential(nn.Linear(2560,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.3),nn.Linear(256,128),nn.LayerNorm(128),nn.GELU())
            self.fusion_head=nn.Sequential(nn.Linear(384 if arm=='skeleton_cnn_qwen' else 256,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.3),nn.Linear(256,7))
    def forward(self,skeleton,raw=None,mask=None,qwen_mean=None):
        hs=self.skeleton_encoder(skeleton)
        if self.arm=='skeleton':return hs
        vectors=[self.skeleton_projection(hs),self.cnn_projection(self.cnn_encoder(raw,mask))]
        if self.arm=='skeleton_cnn_qwen':vectors.append(self.qwen_projection(qwen_mean))
        return self.fusion_head(torch.cat(vectors,1))
    def gradient_groups(self):
        groups={'skeleton':list(self.skeleton_encoder.parameters())}
        if self.arm!='skeleton':
            groups['cnn']=list(self.cnn_encoder.parameters())
            groups['fusion']=list(self.skeleton_projection.parameters())+list(self.cnn_projection.parameters())+list(self.fusion_head.parameters())
            if self.arm=='skeleton_cnn_qwen':groups['qwen_projection']=list(self.qwen_projection.parameters())
        return groups
    def parameter_groups(self,backbone_lr=.001,cnn_lr=None,qwen_lr=.0003,head_lr=.001):
        rates={'skeleton':backbone_lr,'cnn':(self.cnn_config or {}).get('lr',.001) if cnn_lr is None else cnn_lr,'qwen_projection':qwen_lr,'fusion':head_lr}
        return [dict(params=ps,lr=rates[name],name=name) for name,ps in self.gradient_groups().items()]


def build_joint(model_name,arm,cnn_config,num_nodes,dataset,bone_root):
    return JointClassifier(model_name,arm,cnn_config,num_nodes,dataset,bone_root)
