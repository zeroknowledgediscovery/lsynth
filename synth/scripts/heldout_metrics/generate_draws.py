"""Train-only synthesis, held-out evaluation outputs, and independent draw pools."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from validate_gss_synthetic import read
ROOT=Path(__file__).resolve().parents[2]
CONFIGS = {}
B=20
SEED=20261117
DRAW_SEED=7919

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def prepare():
 for dataset,(source,_,_) in CONFIGS.items():
  real=read(ROOT/source); ids=np.random.default_rng(SEED).permutation(len(real));nt=len(real)//2
  out=ROOT/'heldout_runs'/dataset;out.mkdir(parents=True,exist_ok=True)
  real.iloc[ids[:nt]].to_csv(out/'training.csv',index=False)
  real.iloc[ids[nt:]].to_csv(out/'testing.csv',index=False)
  (out/'split.json').write_text(json.dumps({'seed':SEED,'source':source,'source_sha256':digest(ROOT/source),
    'training_source_rows_0based':ids[:nt].tolist(),'testing_source_rows_0based':ids[nt:].tolist(),
    'training_rows':nt,'testing_rows':len(real)-nt,'training_sha256':digest(out/'training.csv'),
    'testing_sha256':digest(out/'testing.csv'),'generator_and_real_evaluator_share_training_partition':True},indent=2)+'\n')
