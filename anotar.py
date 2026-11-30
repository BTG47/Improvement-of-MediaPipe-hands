"""Anotación manual de eventos y visibilidad, sin acceso a predicciones."""
import argparse
import csv
from pathlib import Path
import warnings
import cv2
import numpy as np
import time
from data import VideoReader, VideoAnnotations

class AnnotationSession:
    """Estado editable con historial y visibilidad explícita por cuadro."""
    def __init__(self,n):
        if n<=0:
            raise ValueError('Video vacío')
        self.n=n
        self.events=[]
        self.visible=[None]*n
        self.history=[]
    def snapshot(self):
        self.history.append((self.events.copy(),self.visible.copy()))
    def event(self,i,kind):
        if not 0<=i<self.n or kind not in ('agarrar','soltar'):
            raise ValueError('Evento inválido')
        if (i,kind) in self.events:
            raise ValueError('Evento duplicado')
        self.snapshot()
        self.events.append((i,kind))
    def mark(self,i,value):
        """Marca hasta el siguiente cambio de estado existente."""
        if not 0<=i<self.n or type(value) is not bool:
            raise ValueError('Marca inválida')
        self.snapshot()
        end=next((j for j in range(i+1,self.n) if self.visible[j]!=self.visible[j-1]),self.n)
        self.visible[i:end]=[value]*(end-i)
    def undo(self):
        if self.history:
            self.events,self.visible=self.history.pop()
    def intervals(self):
        if any(v is None for v in self.visible):
            raise ValueError('Visibilidad incompleta: marcar desde cuadro 0')
        start=0
        for i in range(1,self.n+1):
            if i==self.n or self.visible[i]!=self.visible[start]:
                yield start,i-1,int(self.visible[start])
                start=i
    def save(self,folder):
        """Valida antes de escribir ambos CSV; no modifica el video."""
        intervals=list(self.intervals())
        events=sorted(self.events)
        if len(events)!=10 or [k for _,k in events]!=['agarrar','soltar']*5 or len({i for i,_ in events})!=len(events):
            warnings.warn('Revisar conteo, orden y cuadros repetidos de eventos')
        folder=Path(folder)
        folder.mkdir(parents=True,exist_ok=True)
        for name,header,rows in [('eventos_gt.csv',['cuadro','evento'],events),('visibilidad_gt.csv',['inicio','fin','visible'],intervals)]:
            path=folder/name
            temp=path.with_suffix('.tmp')
            with temp.open('w',newline='') as f:
                w=csv.writer(f); w.writerow(header); w.writerows(rows)
            temp.replace(path)


WINDOW = 'Anotacion manual'
COLORS = {'agarrar': (100, 205, 65), 'soltar': (65, 165, 250)}


def timeline_frame(x, left, right, n):
    """Convierte una posicion horizontal en un indice de cuadro valido."""
    return max(0, min(n-1, round((x-left)/max(1, right-left)*(n-1))))


def draw_ui(image, session, index, fps, playing=False, dirty=False,
            help_open=False, message='', confirm_exit=False, size=(1100, 760)):
    """Compone una interfaz independiente de la imagen y devuelve zonas clicables."""
    w, h = max(800, size[0]), max(600, size[1])
    canvas = np.full((h, w, 3), (29, 25, 23), np.uint8)
    hits = {}
    def text(value, x, y, scale=.5, color=(235, 235, 235)):
        cv2.putText(canvas, str(value), (x,y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, 1, cv2.LINE_AA)
    def button(label, action, x, y, width, color=(64, 57, 52)):
        cv2.rectangle(canvas, (x,y), (x+width,y+32), color, -1)
        text(label,x+8,y+21,.47)
        hits[action]=(x,y,x+width,y+32)
    text('HAND MANIPULATION  /  ANOTACION MANUAL',16,26,.65)
    text('SIN GUARDAR' if dirty else 'SIN CAMBIOS PENDIENTES',16,49,.47,
         (80,190,255) if dirty else (150,205,160))
    button('H  Ayuda','h',w-108,12,92)
    panel=250; right=w-panel-16; top=66; bottom=h-148
    ih,iw=image.shape[:2]; ratio=min((right-16)/iw,(bottom-top)/ih)
    nw,nh=max(1,int(iw*ratio)),max(1,int(ih*ratio))
    x=16+(right-16-nw)//2; y=top+(bottom-top-nh)//2
    canvas[y:y+nh,x:x+nw]=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA if ratio<1 else cv2.INTER_LINEAR)
    px=right+16
    text(f'Cuadro {index} / {session.n-1}',px,86,.57)
    text(f'{index/fps:.2f} s / {(session.n-1)/fps:.2f} s',px,109)
    text('REPRODUCIENDO' if playing else 'PAUSA',px,132,.48)
    visible=session.visible[index]
    text('Visibilidad: '+('visible' if visible is True else 'no visible' if visible is False else 'sin anotar'),px,158,.47,
         (100,205,65) if visible is True else (80,190,255) if visible is None else (190,190,190))
    current=[k for j,k in session.events if j==index]
    text('Evento en este cuadro:',px,186)
    text(' / '.join(current) if current else 'Sin evento registrado',px,209,.5,
         COLORS.get(current[0],(180,180,180)) if current else (180,180,180))
    button('G  Agarrar','g',px,222,108,(54,104,42) if 'agarrar' in current else (48,75,42))
    button('S  Soltar','s',px+114,222,108,(38,99,155) if 'soltar' in current else (42,70,100))
    button('V  Visible','v',px,262,108); button('N  No visible','n',px+114,262,108)
    grasps=sum(k=='agarrar' for _,k in session.events); releases=sum(k=='soltar' for _,k in session.events)
    text(f'Agarrar {grasps}/5  |  Soltar {releases}/5',px,317,.48)
    text(f'Visibilidad anotada: {sum(v is not None for v in session.visible)}/{session.n}',px,340,.44)
    text('EVENTOS REGISTRADOS',px,369,.48)
    ordered=sorted(session.events)
    # Prioriza eventos cercanos al cuadro actual cuando la lista no cabe.
    capacity=max(1,(bottom-392)//20)
    start=max(0,min(len(ordered)-capacity,sum(j<index for j,_ in ordered)-capacity//2))
    for row,(j,k) in enumerate(ordered[start:start+capacity]):
        yy=390+row*20
        text(f'{j:5d}  {k}',px,yy,.47,COLORS[k]); hits[f'jump:{j}']=(px,yy-15,w-16,yy+4)
    if not ordered: text('Todavia no hay eventos',px,390,.45,(180,180,180))
    left=16; end=w-17; ty=h-116
    # Una banda de visibilidad y marcas de eventos separadas del cursor.
    for col in range(left,end+1):
        a=timeline_frame(col,left,end,session.n); v=session.visible[a]
        cv2.line(canvas,(col,ty),(col,ty+12),(75,135,70) if v is True else (105,105,105) if v is False else (45,70,110))
    for j,k in ordered:
        xx=left+round(j/max(1,session.n-1)*(end-left))
        cv2.line(canvas,(xx,ty-9),(xx,ty+15),COLORS[k],2)
    xx=left+round(index/max(1,session.n-1)*(end-left))
    cv2.line(canvas,(xx,ty-13),(xx,ty+18),(255,255,255),2)
    hits['timeline']=(left,ty-14,end,ty+19)
    text('Linea temporal: clic para navegar | verde: agarre | naranja: suelta | blanco: cuadro actual',16,ty-19,.45)
    yy=h-84
    for label,action,width in [('A -10','a',66),('< -1','left',60),('Pausa' if playing else 'Play','space',78),('> +1','right',60),('D +10','d',66),('U Deshacer','u',108),('Enter Guardar','enter',124)]:
        button(label,action,left,yy,width); left+=width+7
    text(message[:max(20,(w-35)//8)],16,h-17,.48,(85,195,255))
    if help_open or confirm_exit:
        # Modal dentro del lienzo: no oculta cambios sin una accion explicita.
        hits.clear(); mx=w//2-290; my=h//2-200
        cv2.rectangle(canvas,(mx,my),(mx+580,my+400),(48,43,39),-1)
        cv2.rectangle(canvas,(mx,my),(mx+580,my+400),(130,130,130),1)
        if confirm_exit:
            text('Cambios sin guardar',mx+22,my+38,.7)
            text('Enter: guardar y salir | Esc: descartar y salir',mx+22,my+80,.53)
            text('C: cancelar y continuar editando',mx+22,my+110,.53)
            button('Guardar y salir','enter',mx+22,my+150,170)
            button('Descartar','esc',mx+202,my+150,140)
            button('Cancelar','c',mx+352,my+150,140)
        else:
            text('AYUDA / ATAJOS',mx+22,my+34,.7)
            for j,line in enumerate(['Espacio: reproducir / pausar','Flechas: +/- 1 cuadro | A/D: +/- 10 cuadros','G: agarrar | S: soltar (solo en el cuadro actual)','V/N: visible / no visible hasta el siguiente cambio','U: deshacer | Enter: guardar | Esc: salir','+/-: cambiar tamano | arrastrar bordes: redimensionar','Clic en la linea temporal o evento: navegar','Marca visibilidad desde cuadro 0.','Sin evento registrado NO significa mano abierta.']):
                text(line,mx+22,my+66+j*27,.5)
            button('H  Cerrar ayuda','h',mx+22,my+337,160)
    return canvas,hits


def main():
    """Ejecuta el anotador con controles visibles y navegacion exacta."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entrada',type=Path,required=True)
    parser.add_argument('--salida',type=Path)
    parser.add_argument('--width',type=int,default=1100)
    parser.add_argument('--height',type=int,default=760)
    args=parser.parse_args(); folder=args.salida or args.entrada.parent
    if args.width<800 or args.height<600: parser.error('Tamano minimo: 800 x 600')
    reader=VideoReader(args.entrada)
    try:
        info=reader.get_info(); n=sum(1 for _ in reader); s=AnnotationSession(n)
        if (folder/'eventos_gt.csv').exists() or (folder/'visibilidad_gt.csv').exists():
            gt=VideoAnnotations(folder,info).get_ground_truth()
            if gt.events is not None: s.events=[(e.frame_index,e.event_type.value) for e in gt.events]
            if gt.frames is not None: s.visible=[a.hand_visible for a in gt.frames]
        saved=(s.events.copy(),s.visible.copy())
        i=0; playing=False; shown=-1; iterator=iter(reader); cursor=-1
        message='Marca visibilidad desde cuadro 0. H: ayuda.'
        help_open=False; confirm_exit=False; size=(args.width,args.height); hits={}; pending=[]
        cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW,*size)
        def mouse(event,x,y,flags,param):
            if event!=cv2.EVENT_LBUTTONDOWN: return
            for action,(l,t,r,b) in hits.items():
                if l<=x<=r and t<=y<=b:
                    pending.append(f'jump:{timeline_frame(x,l,r,n)}' if action=='timeline' else action); break
        cv2.setMouseCallback(WINDOW,mouse)
        # waitKeyEx devuelve códigos distintos según el backend de OpenCV.
        # Admitir Enter principal y numérico en ASCII, Qt y X11.
        keys = {
            10: 'enter',
            13: 'enter',
            16777220: 'enter',
            16777221: 'enter',
            65293: 'enter',
            65421: 'enter',
            27: 'esc',
            32: 'space',
            2424832: 'left',
            2555904: 'right',
            65361: 'left',
            65363: 'right',
            81: 'left',
            83: 'right',
        }
        next_tick=time.monotonic()
        while True:
            if shown!=i:
                if i<=cursor: iterator.close(); iterator=iter(reader); cursor=-1
                while cursor<i: frame=next(iterator); cursor=frame.index
                shown=i
            dirty=(s.events,s.visible)!=saved
            canvas,hits=draw_ui(cv2.cvtColor(frame.image,cv2.COLOR_RGB2BGR),s,i,info.fps,playing,dirty,help_open,message,confirm_exit,size)
            cv2.imshow(WINDOW,canvas)
            key=cv2.waitKeyEx(15)
            try:
                if cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1:
                    if dirty:
                        print('Ventana cerrada: cambios sin guardar descartados.')
                    break
            except cv2.error: break
            action=pending.pop(0) if pending else keys.get(key,chr(key).lower() if 0<=key<128 else '')
            try:
                if confirm_exit:
                    if action=='esc': break
                    if action=='c': confirm_exit=False; message='Salida cancelada'
                    if action=='enter': s.save(folder); break
                    continue
                if help_open:
                    if action in ('h','esc'): help_open=False
                    continue
                if action=='esc':
                    if not dirty: break
                    playing=False; confirm_exit=True
                elif action=='h': playing=False; help_open=True
                elif action=='enter':
                    playing=False
                    with warnings.catch_warnings(record=True) as notes:
                        warnings.simplefilter('always'); s.save(folder)
                    saved=(s.events.copy(),s.visible.copy()); message='Guardado' + (' | Revisar conteo y orden de eventos' if notes else '')
                    print(message,folder)
                elif action=='space': playing=not playing; next_tick=time.monotonic()
                elif action in ('a','d','left','right') or action.startswith('jump:'):
                    playing=False; i=max(0,min(n-1,int(action.split(':')[1]) if action.startswith('jump:') else i+{'a':-10,'d':10,'left':-1,'right':1}[action]))
                elif action in ('g','s'):
                    playing=False; kind='agarrar' if action=='g' else 'soltar'; s.event(i,kind); message=f'Registrado: {kind} en cuadro {i}'
                elif action in ('v','n'):
                    playing=False; s.mark(i,action=='v'); message=f'Visibilidad actualizada desde cuadro {i}'
                elif action=='u': playing=False; s.undo(); message='Ultima edicion deshecha'
                elif action in ('+','=','-'):
                    factor=1.15 if action in ('+','=') else 1/1.15
                    size=(max(800,min(2400,round(size[0]*factor))),max(600,min(1600,round(size[1]*factor))))
                    cv2.resizeWindow(WINDOW,*size)
                elif playing and time.monotonic()>=next_tick:
                    i=min(n-1,i+1); playing=i<n-1; next_tick=time.monotonic()+1/info.fps
            except (ValueError,OSError) as exc: message=str(exc); playing=False
    finally:
        if 'iterator' in locals(): iterator.close()
        reader.close(); cv2.destroyAllWindows()


if __name__=='__main__': main()
