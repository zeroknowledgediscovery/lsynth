"""Reproduce four year-specific train-only experiments, with CTAB-GAN at 100 epochs."""
import sys,json,time,subprocess,os,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/heldout_metrics'),str(ROOT/'scripts')]
import generate_draws as gd
CTAB_EPOCHS=100
import generate_gss as gen
from validate_gss_synthetic import read
from evaluate import METHODS, evaluate
from finalize import finalize
from complete_real_baselines import run as complete

def run(d):
 started=time.time();source,folder,prefix=gd.CONFIGS[d];partition=ROOT/'heldout_runs'/d
 train=read(partition/'training.csv');nr=len(read(partition/'testing.csv'));count=len(train)+gd.B*min(128,nr//2)
 output=ROOT/folder;output.mkdir(parents=True,exist_ok=True);out=ROOT/'heldout_metrics'/d;draws=out/'additional_draws';draws.mkdir(parents=True,exist_ok=True)
 manifest_path=out/'draw_manifest.json';manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
 for m in METHODS:
  path=output/f'{prefix}_{m}.csv';poolpath=draws/f'{m}.csv.gz'
  if m in manifest and path.exists() and poolpath.exists():
   assert manifest[m]['evaluation_sha256']==gd.digest(path) and manifest[m]['draw_sha256']==gd.digest(poolpath) and manifest[m]['training_sha256']==gd.digest(partition/'training.csv');continue
  print(d,m,'START train',len(train),'test',nr,'columns',len(train.columns),flush=True);gen.SEED=2026
  if m=='synthpop':
   rbin=os.environ.get('RSCRIPT') or shutil.which('Rscript') or str(ROOT.parent/'r-env/bin/Rscript')
   with (output/'synthpop_training.log').open('w') as log:
    for name,n,seed in [('eval',nr,2026),('pool',count,gd.DRAW_SEED)]:
     dest=output/name;dest.mkdir(exist_ok=True)
     subprocess.run([str(rbin),str(ROOT/'scripts/generate_gss_synthpop.R'),str(partition/'training.csv'),str(dest),prefix,str(n),str(seed)],stdout=sys.stdout, stderr=sys.stderr, check=True)
   evaluated=read(output/'eval'/f'{prefix}_synthpop.csv');pool=read(output/'pool'/f'{prefix}_synthpop.csv')
   for name in ['eval','pool']:
    shutil.copy2(output/name/'synthpop_run.txt',output/f'synthpop_{name}_run.txt')
   shutil.copy2(output/'eval'/'synthpop_methods.csv',output/'synthpop_methods.csv')
   shutil.copy2(output/'eval'/'synthpop_predictor_matrix.csv',output/'synthpop_predictor_matrix.csv')
   for name in ['eval','pool']:shutil.rmtree(output/name)
   (output/'synthpop_training.log').unlink(missing_ok=True)
  elif m=='chow_liu_hybrid':
   evaluated=gen.chow_liu(train,nr,output);pool=gen.chow_liu(train,count,output,sample_seed=gd.DRAW_SEED)
  else:
   cp=ROOT.parent/'year_checkpoints'/f'{d}_ctab{CTAB_EPOCHS}.pkl'
   evaluated=gen.ctab(train,nr,CTAB_EPOCHS,cp,cp.exists());gen.SEED=gd.DRAW_SEED;pool=gen.ctab(train,count,CTAB_EPOCHS,cp,True)
  assert list(evaluated)==list(train) and len(evaluated)==nr and len(pool)==count
  assert all(set(evaluated[c])<=set(train[c]) and set(pool[c])<=set(train[c]) for c in train)
  evaluated.to_csv(path,index=False);pool.to_csv(poolpath,index=False,compression={'method':'gzip','mtime':0})
  manifest[m]={'seed':gd.DRAW_SEED,'rows':count,'conditional_fit_rows':len(train),'compression_draws':gd.B,'compression_rows_per_draw':min(128,nr//2),'training_sha256':gd.digest(partition/'training.csv'),'draw_sha256':gd.digest(poolpath),'evaluation_sha256':gd.digest(path),'evaluation_seed':2026,'held_out_from_generator_fitting':True,'ctab_epochs':CTAB_EPOCHS if m=='ctab_gan' else None}
  manifest_path.write_text(json.dumps(manifest,indent=2)+'\n');print(d,m,'DONE',flush=True)
 evaluate(d);finalize(d);complete(d)
 r=json.loads((out/'results.json').read_text());r['year_radar_experiment']={'dataset':d,'ctab_epochs':CTAB_EPOCHS,'all_methods_refitted':True,'seconds':time.time()-started};(out/'results.json').write_text(json.dumps(r,indent=2)+'\n')
 print(d,'ALL COMPLETE seconds',time.time()-started,flush=True)
