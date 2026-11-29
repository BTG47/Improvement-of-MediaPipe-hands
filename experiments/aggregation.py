"""Agregación micro y macro sin confundir ausencia con cero."""
from .metrics import detection_summary,pck_summary,jitter_summary,ratio
from .event_matching import event_summary


def aggregate_metrics(results):
    """Suma conteos antes de calcular métricas globales; incluye soporte macro."""
    rows=list(results)
    if not rows:
        raise ValueError('No hay resultados')
    if len({r.sequence_id for r in rows})!=len(rows):
        raise ValueError('Secuencias duplicadas')
    if len({(r.version,r.mode,r.pck_threshold,r.event_tolerance) for r in rows})!=1:
        raise ValueError('Configuraciones de evaluación incompatibles')
    micro={}; macro={}
    for name,keys,summary,fields in [
        ('detection',('tp','fn','fp','tn','direct_tp','unknown','available','frames'),detection_summary,('detection_rate','direct_rate','coverage')),
        ('pck',('valid','conditional','correct'),pck_summary,('global_pck','conditional_pck')),
        ('jitter',('sum','count'),jitter_summary,('jitter',)),
        ('events',('tp','fp','fn','error_sum'),event_summary,('precision','recall','f1','mean_error_frames'))]:
        values=[getattr(r,name) for r in rows if getattr(r,name) is not None]
        if not values:
            micro[name]=None
        elif name=='pck':
            micro[name]=summary({k:[sum(v[k][i] for v in values) for i in range(21)] for k in keys})
        else:
            micro[name]=summary({k:sum(v[k] for v in values) for k in keys})
        if name=='events' and values:
            types=sorted({t for v in values for t in v['by_type']})
            micro[name]['by_type']={t:summary({k:sum(v['by_type'][t][k] for v in values if t in v['by_type']) for k in keys}) for t in types}
        macro[name]={}
        for field in fields:
            valid=[v[field] for v in values if v[field] is not None]
            macro[name][field]={'mean':ratio(sum(valid),len(valid)), 'included':len(valid),'excluded':len(rows)-len(valid)}
    return {'version':rows[0].version,'mode':rows[0].mode,'pck_threshold':rows[0].pck_threshold,'event_tolerance':rows[0].event_tolerance,'sequence_ids':[r.sequence_id for r in rows],'micro':micro,'macro':macro}


def compare_metrics(baseline,candidate):
    """Diferencias con signo favorable positivo; porcentajes en pp, F1 en pp."""
    for key in ('version','mode','pck_threshold','event_tolerance'):
        if baseline[key]!=candidate[key]:
            raise ValueError('Evaluaciones incompatibles')
    if set(baseline['sequence_ids'])!=set(candidate['sequence_ids']):
        raise ValueError('Subconjuntos incompatibles')
    out={}
    for group,field,scale,sign in [('detection','detection_rate',1,1),('pck','global_pck',1,1),('jitter','jitter',1,-1),('events','f1',100,1)]:
        a=(baseline['micro'][group] or {}).get(field)
        b=(candidate['micro'][group] or {}).get(field)
        out[field]={'absolute':None if a is None or b is None else sign*(b-a)*scale,'relative_percent':None if a is None or b is None or a==0 else sign*(b-a)/a*100}
    return out
