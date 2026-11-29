"""Referencias temporales de agarre, independientes de la inferencia."""
import numpy as np

def load_object_trajectory(recording):
    """Devuelve poses del objeto objetivo en orden temporal."""
    with np.load(recording.path/'pose.npz',allow_pickle=False) as f:
        poses=f['pose_y']
    if poses.shape != (recording.num_frames,len(recording.object_ids),7):
        raise ValueError(f'Forma de pose_y incorrecta: {recording.id}')
    return poses[:,recording.target_index].astype(np.float64)

def compute_motion(poses):
    """Desplazamiento en unidades originales; NaN indica par no evaluable."""
    poses=np.asarray(poses,dtype=float)
    if poses.ndim!=2 or poses.shape[1]!=7:
        raise ValueError('Se espera N x 7')
    valid=np.isfinite(poses).all(axis=1)&(np.linalg.norm(poses[:,:4],axis=1)>1e-8)
    valid &= ~np.all(poses==[0,0,0,1,0,0,0],axis=1)
    motion=np.full(len(poses),np.nan)
    motion[1:]=np.where(valid[1:]&valid[:-1],np.linalg.norm(np.diff(poses[:,4:],axis=0),axis=1),np.nan)
    return motion

def find_grasp_onset(motion,threshold,persistence):
    """Devuelve inicio de la primera racha sostenida o None."""
    if not np.isfinite(threshold) or threshold<=0 or type(persistence) is not int or persistence<1:
        raise ValueError('Umbral y persistencia deben ser positivos')
    count=0
    for i,value in enumerate(motion):
        count=count+1 if np.isfinite(value) and value>=threshold else 0
        if count==persistence:
            return i-persistence+1
    return None

def generate_grasp_events(index,threshold,persistence):
    """Una referencia física por grabación; no inventa eventos faltantes."""
    return {r.id:find_grasp_onset(compute_motion(load_object_trajectory(r)),threshold,persistence) for r in index.list_recordings()}
