"""Pruebas del motor experimental sin modelos ni dataset externo."""
import json
import pytest
from core import GroundTruth, EventType
from inference.registry import ESTIMATORS
from experiments.runner import ExperimentRunner, Job
from experiments.results import prediction_folder
from test_inference import Source, Estimator


class Annotations:
    def get_ground_truth(self):
        return GroundTruth('synthetic', None, [], frozenset(EventType))


@pytest.fixture
def setup_run(tmp_path, monkeypatch):
    monkeypatch.setitem(ESTIMATORS, 'synthetic', Estimator)
    config = dict(name='test', seed=42, estimator=dict(method='synthetic', params=dict(values=[1]*3+[.1]*3)),
                  refiner=None,event_detector=dict(method='simple',params={}))
    rgb=tmp_path/'rgb'; rgb.write_bytes(b'rgb')
    ref=tmp_path/'ref'; ref.write_bytes(b'gt')
    job=Job('synthetic',lambda:Source(6),lambda info:Annotations(),(rgb,),(ref,),{'camera':'a'})
    return config,job,rgb


def test_run_and_reuse(tmp_path,setup_run):
    config,job,_=setup_run
    out=tmp_path/'first'
    runner=ExperimentRunner(tmp_path,config,dataset='dexycb',split='dev')
    summary=runner.run([job],out,partial=True)
    meta=json.loads((out/'metadata.json').read_text())
    assert meta['status']=='completed' and meta['partial'] and meta['processed_count']==1
    assert summary['micro']['events']['fp']==1
    assert summary['by_group']['camera']['a']['sequence_ids']==['synthetic']
    assert (out/'per_sequence.csv').is_file()
    runner2=ExperimentRunner(tmp_path,config,dataset='dexycb',split='dev',mode='events')
    assert runner2.run([job],tmp_path/'second',reuse=out)['micro']['events']['fp']==1
    with pytest.raises(FileExistsError): runner.run([job],out)


@pytest.mark.parametrize('change',['rgb','csv','config','status'])
def test_reuse_rejected(tmp_path,setup_run,change):
    config,job,rgb=setup_run
    out=tmp_path/'first'
    ExperimentRunner(tmp_path,config,dataset='dexycb',split='dev',mode='pose').run([job],out)
    if change=='rgb': rgb.write_bytes(b'changed')
    elif change=='csv': (prediction_folder(out,'synthetic')/'puntos.csv').write_text('bad')
    elif change=='config': config['seed']=43
    else:
        p=out/'metadata.json'; m=json.loads(p.read_text()); m['status']='failed'; p.write_text(json.dumps(m))
    second=tmp_path/'second'
    with pytest.raises(ValueError):
        ExperimentRunner(tmp_path,config,dataset='dexycb',split='dev',mode='events').run([job],second,reuse=out)
    assert json.loads((second/'metadata.json').read_text())['status']=='failed'
    assert not (second/'metrics.json').exists()


def test_failure_preserves_predictions(tmp_path,setup_run):
    config,job,_=setup_run
    def fail(info): raise RuntimeError('GT inválido')
    job.annotation_factory=fail
    out=tmp_path/'failed'
    with pytest.raises(RuntimeError): ExperimentRunner(tmp_path,config,dataset='own',split=None).run([job],out)
    assert (prediction_folder(out,'synthetic')/'puntos.csv').exists()
    assert json.loads((out/'metadata.json').read_text())['status']=='failed'


def test_cli_guards():
    import subprocess,sys
    from pathlib import Path
    cli=Path(__file__).resolve().parents[1]/'benchmark.py'
    for args in (['--split','test'],['--split','test','--confirm-test','--limit','1'],['--limit','0'],['--dataset','own','--split','dev']):
        result=subprocess.run([sys.executable,str(cli),'--config','missing.yaml',*args],capture_output=True)
        assert result.returncode==2


def test_compare_runs(tmp_path,setup_run):
    from experiments.results import compare_runs
    config,job,rgb=setup_run
    a,b=tmp_path/'a',tmp_path/'b'
    runner=ExperimentRunner(tmp_path,config,dataset='dexycb',split='dev')
    runner.run([job],a)
    runner.run([job],b)
    result=compare_runs(a,b)
    assert result['differences']['jitter']['absolute']==0
    assert result['common_jitter']['baseline']['count']==84
    rgb.write_bytes(b'other')
    c=tmp_path/'c'; runner.run([job],c)
    with pytest.raises(ValueError): compare_runs(a,c)


def test_refiner_initial(tmp_path,setup_run,monkeypatch):
    from core import PoseRefiner
    from inference.registry import REFINERS
    from test_inference import pose
    class Refiner(PoseRefiner):
        def refine(self,source,poses):
            return [pose(i,1) for i in range(len(poses))]
    monkeypatch.setitem(REFINERS,'test',Refiner)
    config,job,_=setup_run
    config['refiner']={'method':'test','params':{}}
    a,b=tmp_path/'a',tmp_path/'b'
    ExperimentRunner(tmp_path,config,dataset='dexycb',split='dev').run([job],a)
    ExperimentRunner(tmp_path,config,dataset='dexycb',split='dev',mode='events').run([job],b,reuse=a)
    for p in (a,b): assert (prediction_folder(p,'synthetic')/'initial'/'puntos.csv').exists()


def test_full_reuse_matches_fresh(tmp_path, setup_run, monkeypatch):
    """El modo full con caché recalcula eventos y métricas sin ejecutar pose."""
    config, job, _ = setup_run
    a, b = tmp_path/'fresh', tmp_path/'cached'
    runner = ExperimentRunner(tmp_path, config, dataset='dexycb', split='dev')
    first = runner.run([job], a)
    def forbidden(*args, **kwargs):
        raise AssertionError('No debe ejecutarse el estimador')
    monkeypatch.setattr(Estimator, 'estimate', forbidden)
    second = runner.run([job], b, reuse=a)
    assert first == second
    from experiments.results import compare_runs
    assert compare_runs(a, b)['common_jitter']['baseline'] == compare_runs(a, b)['common_jitter']['candidate']


def test_full_reuse_refiner(tmp_path, setup_run, monkeypatch):
    """Conserva las poses iniciales y refinadas al reutilizar un run de pose."""
    from core import PoseRefiner
    from inference.registry import REFINERS
    from test_inference import pose
    class Refiner(PoseRefiner):
        def refine(self, source, poses):
            return [pose(i, 1) for i in range(len(poses))]
    monkeypatch.setitem(REFINERS, 'test', Refiner)
    config, job, _ = setup_run
    config['refiner'] = {'method':'test','params':{}}
    a,b,c = (tmp_path/x for x in ('pose','cached','fresh'))
    ExperimentRunner(tmp_path,config,dataset='dexycb',split='dev',mode='pose').run([job],a)
    runner = ExperimentRunner(tmp_path,config,dataset='dexycb',split='dev')
    expected = runner.run([job],c)
    def forbidden(*args, **kwargs):
        raise AssertionError('No debe ejecutarse el refinador')
    monkeypatch.setattr(Refiner, 'refine', forbidden)
    assert runner.run([job],b,reuse=a) == expected
    assert (prediction_folder(b,'synthetic')/'initial'/'puntos.csv').read_bytes() == (prediction_folder(a,'synthetic')/'initial'/'puntos.csv').read_bytes()
