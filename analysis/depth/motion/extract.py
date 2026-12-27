"""Compute IF1 camera motion over each evaluated dt1 input. No images or poses exported."""
import csv
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

data = Path.home() / "evflow-data/MVSEC/indoor_flying1_data.h5"
ids = np.array([450,700,950,977,1000,1030,1061,1300,1550,1800])
with h5py.File(data) as f:
    zero = f.attrs['t0']
    maps = f['flow_dt1']
    keys = sorted(maps.keys())
    t = np.array([[maps[keys[i+j]].attrs['timestamp'] for j in (0,1)] for i in ids]) - zero
with h5py.File("indoor_flying1_gt.hdf5") as f:
    left = f["davis/left"]
    ts = left['pose_ts'][:] - zero
    poses = left['pose'][:]
    depth_ts = left['depth_image_raw_ts'][:] - zero
assert np.all(np.diff(ts)>0) and ts[0] <= t.min() and ts[-1] >= t.max()
assert np.allclose(np.linalg.det(poses[:,:3,:3]), 1)
rot = Slerp(ts, Rotation.from_matrix(poses[:,:3,:3]))
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['frame','start_s','end_s','gt_index','dt_ms','max_pose_gap_ms','translation_mm','rotation_deg','speed_m_s','angular_deg_s','lateral_m_s','forward_m_s','speed_3dt_m_s','angular_3dt_deg_s'])
def measure(a,b):
    p = np.array([np.interp([a,b],ts,d) for d in poses[:,:3,3].T])
    r0,r1 = rot([a,b])
    dx = r0.inv().apply(p[:,1]-p[:,0])
    angle = np.degrees((r0.inv()*r1).magnitude())
    return np.linalg.norm(dx)/(b-a), angle/(b-a), dx/(b-a)
for i,(a,b) in zip(ids,t):
    dt = b-a
    j = np.searchsorted(ts,a,side="right")-1
    k = np.searchsorted(ts,b)
    gap = np.diff(ts[j:k+1]).max()
    v,w,xyz = measure(a,b)
    v3,w3,_ = measure(a-dt,b+dt)
    writer.writerow([i,a,b,np.argmin(abs(depth_ts-a)),dt*1000,gap*1000,1000*v*dt,w*dt,v,w,np.linalg.norm(xyz[:2]),xyz[2],v3,w3])
