"""Convert donor normalized measurements through metric units before blending."""
import json
from pathlib import Path
import numpy as np


class UnifiedPairScale:
    def __init__(self,fields,units,source_torso,source_shoulder,target_torso,target_shoulder):
        self.fields=fields;self.units=units;self.source_torso=source_torso;self.source_shoulder=source_shoulder
        self.target_torso=target_torso;self.target_shoulder=target_shoulder

    @classmethod
    def fitting(cls,c,target_torso):
        fields=c.data['fields'].tolist();raw=c.data['raw'];train=c.train
        torso=np.full(len(raw),np.nan);shoulder=torso.copy()
        def estimate(metric,normalized):
            a=raw[train,:,fields.index(metric)];b=raw[train,:,fields.index(normalized)]
            valid=np.isfinite(a)&np.isfinite(b)&(b>1e-4)
            return np.nanmedian(np.where(valid,a/np.maximum(b,1e-8),np.nan),axis=1)
        torso[train]=estimate('left_hand_head_distance','left_hand_head_distance_norm')
        shoulder[train]=estimate('stance_width_m','stance_width')
        fallback=estimate('hand_gap_m','hand_gap');missing=~np.isfinite(shoulder[train]);shoulder[train[missing]]=fallback[missing]
        if not np.isfinite(torso[train]).all() or not np.isfinite(shoulder[train]).all():raise ValueError('Missing fitting donor body scale')
        catalog=json.loads(Path('out/time_series_tabular_motion/field_catalog_v09.json').read_text(encoding='utf8'))['fields']
        return cls(fields,{k:catalog[k]['unit'] for k in fields},torso,shoulder,target_torso,float(np.median(shoulder[train])))

    def to_metric(self,curve,clip,cols):
        result=curve.copy()
        for j,col in enumerate(cols):
            unit=self.units[self.fields[col]]
            if unit=='torso_length':result[:,j]*=self.source_torso[clip]
            elif unit=='shoulder_width':result[:,j]*=self.source_shoulder[clip]
        return result

    def normalize(self,output):
        for j,name in enumerate(self.fields):
            if self.units[name]=='torso_length':output[:,j]/=self.target_torso
            elif self.units[name]=='shoulder_width':output[:,j]/=self.target_shoulder
        # Redundant metric/normalized fields share exactly one target scale.
        for metric,normalized,scale in [('hand_gap_m','hand_gap',self.target_shoulder),('stance_width_m','stance_width',self.target_shoulder)]:
            if metric in self.fields and normalized in self.fields:
                output[:,self.fields.index(normalized)]=output[:,self.fields.index(metric)]/scale
        return output
