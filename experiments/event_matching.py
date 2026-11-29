"""Emparejamiento temporal uno a uno, con prioridad a la cardinalidad."""
from core import EventType
from .metrics import ratio


def match_events(predictions, references, tolerance=5):
    """Devuelve pares de índices originales (predicción, referencia).

    Programación dinámica por tipo y orden temporal: maximiza pares,
    después minimiza error absoluto. Los duplicados conservan su identidad.
    """
    if type(tolerance) is not int or tolerance < 0:
        raise ValueError('Tolerancia inválida')
    pairs=[]
    for kind in EventType:
        p=sorted((e.frame_index,i) for i,e in enumerate(predictions) if e.event_type==kind)
        r=sorted((e.frame_index,i) for i,e in enumerate(references) if e.event_type==kind)
        # Cada celda contiene cardinalidad, costo negativo y acción óptima.
        n,m=len(p),len(r)
        dp=[[(0,0) for _ in range(m+1)] for _ in range(n+1)]
        actions=[[0]*(m+1) for _ in range(n+1)]
        for i in range(1,n+1):
            for j in range(1,m+1):
                options=[(dp[i-1][j],1),(dp[i][j-1],2)]
                d=abs(p[i-1][0]-r[j-1][0])
                if d<=tolerance:
                    k,c=dp[i-1][j-1]
                    options.append(((k+1,c-d),3))
                dp[i][j],actions[i][j]=max(options)
        i,j=n,m
        while i and j:
            a=actions[i][j]
            if a==3:
                pairs.append((p[i-1][1],r[j-1][1])); i-=1; j-=1
            elif a==1:
                i-=1
            else:
                j-=1
    return sorted(pairs)


def event_summary(c):
    """Precision, recall y F1 como proporciones entre cero y uno."""
    tp,fp,fn=c['tp'],c['fp'],c['fn']
    return dict(c,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
                f1=ratio(2*tp,2*tp+fp+fn),mean_error_frames=ratio(c['error_sum'],tp))


def compute_event_metrics(predictions,references,evaluated_types,tolerance=5):
    """Excluye tipos no evaluables y referencias desconocidas."""
    if type(tolerance) is not int or tolerance<0:
        raise ValueError('Tolerancia inválida')
    if references is None or not evaluated_types:
        return None
    by_type={}
    for kind in sorted(evaluated_types,key=lambda t:t.value):
        p=[e for e in predictions if e.event_type==kind]
        r=[e for e in references if e.event_type==kind]
        matches=match_events(p,r,tolerance)
        by_type[kind.value]=event_summary(dict(tp=len(matches),fp=len(p)-len(matches),fn=len(r)-len(matches),error_sum=sum(abs(p[i].frame_index-r[j].frame_index) for i,j in matches)))
    total={k:sum(v[k] for v in by_type.values()) for k in ('tp','fp','fn','error_sum')}
    return dict(event_summary(total),by_type=by_type)
