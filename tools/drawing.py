"""Dibujo de landmarks en copias RGB, compartido por herramientas de análisis."""
import cv2
import numpy as np

EDGES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
         (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
         (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]

def draw_landmarks(image, points, color=(0,255,80), indices=False):
    """Devuelve copia RGB; omite puntos inválidos o fuera de imagen."""
    out = image.copy()
    if points is None:
        return out
    h,w = out.shape[:2]
    valid = np.isfinite(points).all(axis=1) & (points[:,0]>=0) & (points[:,0]<w) & (points[:,1]>=0) & (points[:,1]<h)
    def xy(i):
        return tuple(map(int, np.rint(points[i])))
    for a,b in EDGES:
        if valid[a] and valid[b]:
            cv2.line(out,xy(a),xy(b),color,2)
    for i in range(21):
        if valid[i]:
            cv2.circle(out,xy(i),3,color,-1)
            if indices:
                cv2.putText(out,str(i),xy(i),cv2.FONT_HERSHEY_SIMPLEX,.35,color,1)
    return out
