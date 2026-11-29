"""Pruebas de lectores, particiones y referencias con fixtures pequeñas."""
from types import SimpleNamespace
import numpy as np
import cv2
import pytest
from data import ImageReader,VideoReader
from data.grasp_ground_truth import compute_motion,find_grasp_onset
from data.splits import generate_splits,validate_splits

def test_image_reader(tmp_path):
    for i in (1,10,2):
        image=np.zeros((8,10,3),np.uint8); image[:,:,2]=i
        cv2.imwrite(str(tmp_path/f'frame_{i}.png'),image)
    reader=ImageReader(tmp_path)
    it=iter(reader)
    assert next(it).image[0,0,0]==1
    assert reader.read_frame(2).image[0,0,0]==10
    assert next(it).image[0,0,0]==2
    assert len(list(reader))==3
    with pytest.raises(IndexError): reader.read_frame(-1)

def test_image_corrupt(tmp_path):
    (tmp_path/'bad.jpg').write_text('bad')
    with pytest.raises(ValueError): ImageReader(tmp_path)

def test_video(tmp_path):
    path=tmp_path/'test.avi'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),30,(32,24))
    if not writer.isOpened(): pytest.skip('Codec MJPG no disponible')
    for i in range(4): writer.write(np.full((24,32,3),i*40,np.uint8))
    writer.release()
    reader=VideoReader(path)
    it=iter(reader)
    assert next(it).index==0
    assert reader.read_frame(3).index==3
    assert next(it).index==1
    assert len(list(reader))==4
    it.close(); reader.close()

@pytest.mark.parametrize('motion,expected', [([np.nan,0,0,5,5,5],3),([np.nan,0,5,0,0],None),([np.nan,5,np.nan,5,5],None),([np.nan,0,0],None)])
def test_onset(motion,expected):
    assert find_grasp_onset(motion,3,3)==expected

def test_motion_invalid():
    poses=np.array([[0,0,0,1,1,0,0],[0,0,0,1,2,0,0],[0,0,0,1,0,0,0],[0,0,0,1,3,0,0]])
    m=compute_motion(poses)
    assert m[1]==1 and np.isnan(m[[0,2,3]]).all()

def test_splits():
    records=[SimpleNamespace(id=f's/{o}_{i}',recording_id=f'{o}_{i}',target_id=o,hand_side='left' if i<(2 if o%2 else 3) else 'right') for o in range(20) for i in range(5)]
    index=SimpleNamespace(list_recordings=lambda:records)
    splits=generate_splits(index)
    assert splits==generate_splits(index)
    assert [len(splits[k]) for k in ('dev','val','test')]==[60,20,20]
    splits['test'].append(splits['dev'][0])
    with pytest.raises(ValueError): validate_splits(index,splits)

@pytest.fixture
def tiny_dataset(tmp_path):
    import yaml
    from data import DexYCBIndex
    r=tmp_path/'subject'/'recording'; c=r/'123'; c.mkdir(parents=True)
    (r/'meta.yml').write_text(yaml.safe_dump(dict(serials=['123'],num_frames=2,ycb_ids=[5,21],ycb_grasp_ind=1,mano_sides=['right'])))
    np.savez(r/'pose.npz',pose_y=np.tile(np.array([0,0,0,1,1,0,0],np.float32),(2,2,1)))
    for i in range(2):
        cv2.imwrite(str(c/f'color_{i:06d}.jpg'),np.zeros((480,640,3),np.uint8))
        cv2.imwrite(str(c/f'aligned_depth_to_color_{i:06d}.png'),np.zeros((480,640),np.uint16))
        mask=np.zeros((480,640),np.uint8)
        points=np.full((1,21,2),-1,np.float32)
        if i: mask[0,0]=255; points[0,0]=[10,20]
        np.savez(c/f'labels_{i:06d}.npz',seg=mask,joint_2d=points)
    return DexYCBIndex(tmp_path,'subject')

def test_index_annotations(tiny_dataset):
    from data import DexYCBReader,DexYCBAnnotations
    from data.validation import validate_dataset
    from data.grasp_ground_truth import load_object_trajectory
    validate_dataset(tiny_dataset)
    s=tiny_dataset.list_sequences()[0]
    assert s.recording.target_id==21
    assert load_object_trajectory(s.recording).shape==(2,7)
    reader=DexYCBReader(s)
    assert len(list(reader))==2
    assert not hasattr(reader,'recording')
    gt=DexYCBAnnotations(s,{s.recording.id:1}).get_ground_truth()
    assert gt.frames[0].landmarks is None and not gt.frames[0].hand_visible
    assert gt.frames[1].hand_visible and np.isnan(gt.frames[1].landmarks[1]).all()
    assert gt.events[0].frame_index==1
    assert DexYCBAnnotations(s).get_ground_truth().events is None
    (s.path/'labels_000001.npz').unlink()
    assert len(list(reader))==2
    with pytest.raises(ValueError): validate_dataset(tiny_dataset)

def test_video_annotations(tmp_path):
    from core import SequenceInfo
    from data import VideoAnnotations
    info=SequenceInfo('own',30,4,640,480)
    (tmp_path/'visibilidad_gt.csv').write_text('inicio,fin,visible\n0,1,1\n2,3,0\n')
    (tmp_path/'eventos_gt.csv').write_text('cuadro,evento\n1,agarrar\n3,soltar\n')
    gt=VideoAnnotations(tmp_path,info).get_ground_truth()
    assert [f.hand_visible for f in gt.frames]==[True,True,False,False]
    assert len(gt.events)==2
    (tmp_path/'visibilidad_gt.csv').write_text('inicio,fin,visible\n0,1,1\n3,3,0\n')
    with pytest.raises(ValueError): VideoAnnotations(tmp_path,info).get_ground_truth()
