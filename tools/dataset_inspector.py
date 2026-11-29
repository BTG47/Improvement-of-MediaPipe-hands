"""Auditoría estructural y exportación de estadísticas portables."""
import csv
import json
from pathlib import Path
from data.queries import get_dataset_summary
from data.validation import validate_dataset

def inspect_dataset(index,output):
    """Comprueba nombres y registra metadatos sin generar referencias."""
    validate_dataset(index)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    summary=get_dataset_summary(index)
    (output/'dataset_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (output/'recordings.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['subject_id','recording_id','target_object','hand_side','num_frames','cameras'])
        for r in index.list_recordings():
            writer.writerow([r.subject_id,r.recording_id,r.target_id,r.hand_side,r.num_frames,len(r.cameras)])
    return summary
