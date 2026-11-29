"""Exporta un video comparativo de predicciones guardadas sobre el mismo RGB."""
import argparse
from pathlib import Path
import os
import cv2
import numpy as np
from dataclasses import asdict
from benchmark import dexycb_jobs, own_jobs
from experiments.results import files_hash, reuse_prediction
from tools.research import read_run
from tools.drawing import draw_landmarks


def panel(frame, prediction, title):
    """Dibuja procedencia y eventos del cuadro, sin alterar la fuente."""
    pose=prediction.poses[frame.index]
    rgb=draw_landmarks(frame.image,pose.landmarks)
    out=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    out=cv2.copyMakeBorder(out,52,0,0,0,cv2.BORDER_CONSTANT,value=(20,20,20))
    events=', '.join(e.event_type.value for e in prediction.events if e.frame_index==frame.index)
    cv2.putText(out,f'{title} | {frame.index} | {pose.source.value}',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
    cv2.putText(out,events or '-',(8,42),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,220,255),1)
    return out


def render(source, a, b, output):
    """Escribe MP4 sin audio; elimina archivo temporal si falla el recorrido."""
    output=Path(output)
    if output.suffix.lower()!='.mp4' or output.exists():
        raise ValueError('Se requiere un MP4 de salida nuevo')
    info=source.get_info()
    if a.sequence_id!=info.sequence_id or b.sequence_id!=info.sequence_id:
        raise ValueError('Identidad incompatible')
    a.validate(info.num_frames); b.validate(info.num_frames)
    output.parent.mkdir(parents=True,exist_ok=True)
    import tempfile
    fd,path=tempfile.mkstemp(suffix='.mp4',dir=output.parent); os.close(fd)
    temp=Path(path)
    writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),info.fps,(2*info.width,info.height+52+(info.height%2)))
    try:
        if not writer.isOpened(): raise RuntimeError('Codec MP4 no disponible')
        n=0
        for frame in source:
            if frame.index!=n: raise ValueError('Índice discontinuo')
            image=np.hstack([panel(frame,a,'Baseline'),panel(frame,b,'Candidato')])
            if info.height%2: image=cv2.copyMakeBorder(image,0,1,0,0,cv2.BORDER_CONSTANT)
            writer.write(image); n+=1
        if n!=len(a.poses) or n!=len(b.poses): raise ValueError('Longitud incompatible')
        writer.release()
        if temp.stat().st_size==0: raise RuntimeError('Salida vacía')
        os.link(temp,output)
    finally:
        writer.release(); temp.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('baseline','candidate','output'): parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--sequence',required=True)
    args=parser.parse_args()
    ma,_=read_run(args.baseline); mb,_=read_run(args.candidate)
    for key in ('dataset','split','mode','input_condition','evaluation_version','evaluation_parameters'):
        if ma[key]!=mb[key]: raise ValueError(f'Runs incompatibles: {key}')
    if set(ma['sequence_ids'])!=set(mb['sequence_ids']): raise ValueError('Subconjuntos incompatibles')
    if ma['split']=='test': raise ValueError('Visualización de investigación limitada a dev/val y propios')
    sid=args.sequence
    ea,eb=ma['sequences'][sid],mb['sequences'][sid]
    if any(ea[k]!=eb[k] for k in ('input','reference_hash')): raise ValueError('Entrada o referencia incompatible')
    jobs,_,_=dexycb_jobs(ma['split'],None) if ma['dataset']=='dexycb' else own_jobs(None)
    job=next(j for j in jobs if j.sequence_id==sid)
    source=job.source_factory()
    try:
        identity=dict(asdict(source.get_info()),rgb_hash=files_hash(job.rgb_paths))
        if files_hash(job.reference_paths)!=ea['reference_hash']: raise ValueError('Referencia actual modificada')
        a=reuse_prediction(args.baseline,sid,ma['pose_signature'],identity)
        b=reuse_prediction(args.candidate,sid,mb['pose_signature'],identity)
        render(source,a,b,args.output)
    finally: source.close()
    print('Salida:',args.output)

if __name__=='__main__': main()
