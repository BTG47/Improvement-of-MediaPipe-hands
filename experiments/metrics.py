"""Métricas espaciales y temporales con contadores agregables."""
import numpy as np
from core import PoseSource


def ratio(n, d, scale=1):
    """Devuelve None cuando no existe denominador evaluable."""
    return float(scale*n/d) if d else None


def compute_detection(poses, frames):
    """Distingue cobertura, detección directa y recuperación temporal."""
    counts = dict(tp=0, fn=0, fp=0, tn=0, direct_tp=0, unknown=0,
                  available=sum(p.landmarks is not None for p in poses), frames=len(poses))
    for i, p in enumerate(poses):
        visible = None if frames is None else frames[i].hand_visible
        present = p.landmarks is not None
        if visible is None:
            counts['unknown'] += 1
        elif visible:
            counts['tp' if present else 'fn'] += 1
            counts['direct_tp'] += int(p.source is PoseSource.DETECTED)
        else:
            counts['fp' if present else 'tn'] += 1
    return detection_summary(counts)


def detection_summary(c):
    """Calcula porcentajes a partir de conteos acumulados."""
    return dict(c, detection_rate=ratio(c['tp'], c['tp']+c['fn'],100),
                direct_rate=ratio(c['direct_tp'],c['tp']+c['fn'],100),
                coverage=ratio(c['available'],c['frames'],100))


def compute_pck(poses, frames, threshold=10.0):
    """Penaliza ausencias en PCK global y excluye GT inválido."""
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError('Umbral PCK inválido')
    valid = np.zeros(21,dtype=np.int64)
    conditional = valid.copy()
    correct = valid.copy()
    if frames is not None:
        for p, f in zip(poses,frames,strict=True):
            if f.landmarks is None:
                continue
            mask = np.isfinite(f.landmarks).all(axis=1) & ~np.all(f.landmarks == -1,axis=1)
            valid += mask
            if p.landmarks is not None:
                conditional += mask
                distance = np.linalg.norm(p.landmarks.astype(float)-f.landmarks,axis=1)
                correct += mask & (distance <= threshold)
    return pck_summary(dict(valid=valid.tolist(),conditional=conditional.tolist(),correct=correct.tolist()))


def pck_summary(c):
    """Resume los conteos globales y por landmark."""
    return dict(c, global_pck=ratio(sum(c['correct']),sum(c['valid']),100),
                conditional_pck=ratio(sum(c['correct']),sum(c['conditional']),100),
                per_landmark=[ratio(a,b,100) for a,b in zip(c['correct'],c['valid'])])


def jitter_values(poses):
    """Magnitudes de segunda diferencia; NaN representa soporte ausente."""
    a = np.full((len(poses),21,2),np.nan)
    for i,p in enumerate(poses):
        if p.landmarks is not None:
            a[i] = p.landmarks
    return np.linalg.norm(a[2:]-2*a[1:-1]+a[:-2],axis=2)


def jitter_summary(c):
    """Media en píxeles por cuadro al cuadrado."""
    return dict(c, jitter=ratio(c['sum'],c['count']))


def compute_jitter(poses):
    """No une cuadros separados por huecos ni rellena ausencias con cero."""
    a = jitter_values(poses)
    return jitter_summary(dict(sum=float(np.nansum(a)),count=int(np.isfinite(a).sum())))


def common_jitter(baseline, candidate):
    """Compara exclusivamente tripletas disponibles en ambas predicciones."""
    baseline.validate(); candidate.validate()
    if baseline.sequence_id != candidate.sequence_id or len(baseline.poses)!=len(candidate.poses):
        raise ValueError('Secuencias incompatibles')
    a,b = jitter_values(baseline.poses),jitter_values(candidate.poses)
    mask = np.isfinite(a)&np.isfinite(b)
    n = int(mask.sum())
    return {'baseline':jitter_summary(dict(sum=float(a[mask].sum()),count=n)),
            'candidate':jitter_summary(dict(sum=float(b[mask].sum()),count=n))}
