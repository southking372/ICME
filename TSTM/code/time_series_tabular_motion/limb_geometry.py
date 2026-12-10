"""Shared direction geometry matching convert.measure conventions."""
import numpy as np

def normalize(vectors):
    return vectors/np.maximum(np.linalg.norm(vectors,axis=-1,keepdims=True),1e-12)

def torso_basis(lean_deg,lateral_deg):
    lean=np.deg2rad(lean_deg);lateral=np.deg2rad(lateral_deg)
    up=np.stack((np.sin(lateral),np.cos(lateral)*np.cos(lean),np.cos(lateral)*np.sin(lean)),axis=-1)
    right=np.stack((np.cos(lateral),-np.sin(lateral)*np.cos(lean),-np.sin(lateral)*np.sin(lean)),axis=-1)
    forward=np.stack((np.zeros_like(lean),-np.sin(lean),np.cos(lean)),axis=-1)
    return np.stack((right,up,forward),axis=-1)

def arm_directions(angles,lean,lateral,side):
    sign=-1 if side=='left' else 1
    elevation,forward,outward=np.moveaxis(np.deg2rad(angles),-1,0)
    x=sign*np.sin(outward);z=np.sin(forward)
    horizontal=x*x+z*z
    factor=np.maximum(1,np.sqrt(horizontal))
    x=x/factor;z=z/factor
    y=np.sqrt(np.maximum(0,1-x*x-z*z))
    plus=np.stack((x,y,z),axis=-1);minus=np.stack((x,-y,z),axis=-1)
    basis=torso_basis(lean,lateral)
    plus_y=np.einsum('...j,...j->...',basis[...,1,:],plus)
    minus_y=np.einsum('...j,...j->...',basis[...,1,:],minus)
    desired=-np.cos(elevation)
    return np.where((abs(plus_y-desired)<abs(minus_y-desired))[...,None],plus,minus)

def arm_angles(directions,lean,lateral,side):
    directions=normalize(directions)
    basis=torso_basis(lean,lateral)
    global_y=np.einsum('...j,...j->...',basis[...,1,:],directions)
    sign=-1 if side=='left' else 1
    return np.stack((np.rad2deg(np.arccos(np.clip(-global_y,-1,1))),
                     np.rad2deg(np.arcsin(np.clip(directions[...,2],-1,1))),
                     np.rad2deg(np.arcsin(np.clip(sign*directions[...,0],-1,1)))),axis=-1)

def component_directions(angles,downward=False):
    forward,outward=np.moveaxis(np.sin(np.deg2rad(angles)),-1,0)
    factor=np.maximum(1,np.hypot(forward,outward))
    forward=forward/factor;outward=outward/factor
    vertical=np.sqrt(np.maximum(0,1-forward*forward-outward*outward))
    if downward:vertical=-vertical
    return np.stack((outward,vertical,forward),axis=-1)

def component_angles(directions):
    directions=normalize(directions)
    return np.rad2deg(np.arcsin(np.clip(directions[...,[2,0]],-1,1)))

def trunk_inclination(lean,lateral):
    return np.rad2deg(np.arccos(np.clip(np.cos(np.deg2rad(lean))*np.cos(np.deg2rad(lateral)),-1,1)))
