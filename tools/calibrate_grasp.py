"""Exploración de referencias temporales exclusivamente sobre dev."""
import argparse
import csv
import os
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from data import DexYCBIndex
from data.splits import load_splits
from data.grasp_ground_truth import load_object_trajectory,compute_motion,find_grasp_onset

BASE=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threshold',type=float,default=0.003)
    parser.add_argument('--persistence',type=int,default=3)
    parser.add_argument('--recording',help='Grabación de dev para visualizar')
    args=parser.parse_args()
    if not np.isfinite(args.threshold) or args.threshold <= 0:
        parser.error('El umbral debe ser positivo y finito')
    if args.persistence < 1:
        parser.error('La persistencia debe ser al menos 1')
    load_dotenv(BASE/'.env')
    index=DexYCBIndex(os.environ['DEXYCB_ROOT'],os.getenv('DEXYCB_SUBJECT','20200709-subject-01'))
    allowed=set(load_splits(index,BASE/'configs/splits')['dev'])
    rows=[r for r in index.list_recordings() if r.id in allowed]
    if args.recording:
        rows=[r for r in rows if r.recording_id==args.recording]
        if not rows:
            parser.error('Grabación no pertenece a dev')
    # Identificar cada reporte por su alcance y parámetros efectivos.
    scope = args.recording or "dev"
    filename = (
        f"calibration_{scope}_threshold_{args.threshold}"
        f"_persistence_{args.persistence}.csv"
    )

    out = BASE / "datasets/derived/dexycb" / filename
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['recording_id','target_id','frame','motion','candidate_onset','threshold','persistence'])
        for r in rows:
            motion=compute_motion(load_object_trajectory(r))
            onset=find_grasp_onset(motion,args.threshold,args.persistence)
            print(r.recording_id,'objeto',r.target_id,'candidato',onset,'pares inválidos',int(np.isnan(motion[1:]).sum()))
            for i,m in enumerate(motion):
                writer.writerow([r.recording_id,r.target_id,i,m,onset,args.threshold,args.persistence])
            if args.recording:
                import matplotlib.pyplot as plt
                plt.plot(motion,label='Desplazamiento por cuadro')
                plt.axhline(args.threshold,ls='--',label='Umbral')
                if onset is not None: plt.axvline(onset,ls=':',label='Candidato')
                plt.xlabel('Cuadro'); plt.ylabel('Unidades originales'); plt.legend()
    print('Reporte exploratorio:',out)
    # Cerrar el CSV antes de abrir la ventana gráfica bloqueante.
    if args.recording:
        plt.show()

if __name__=='__main__':
    main()
