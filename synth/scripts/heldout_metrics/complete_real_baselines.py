"""Complete like-for-like real baselines, preserving original full-sample results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from generate_draws import ROOT,CONFIGS
from finalize import known_encode
from metrics import fit_conditional,probabilities,summarize
from evaluate import METHODS,SEED
from validate_gss_synthetic import read

def run(dataset):
 out=ROOT/'heldout_metrics'/dataset
 result=json.loads((out/'results.json').read_text())
 train=read(ROOT/'heldout_runs'/dataset/'training.csv');test=read(ROOT/'heldout_runs'/dataset/'testing.csv')
 schema=json.loads((out/'training_schema.json').read_text());t=known_encode(train,schema);r=known_encode(test,schema)
 pools={m:known_encode(read(out/'additional_draws'/f'{m}.csv.gz'),schema) for m in METHODS}
 permutation=np.random.default_rng(SEED+3000).permutation(len(t));nf=len(t)//2
 a_ids,b_ids=permutation[:nf],permutation[nf:2*nf]
 a,b=t[a_ids],t[b_ids]
 details=[]
 for depth in [8,4]:
  for j in range(t.shape[1]):
   pred=np.delete(np.arange(t.shape[1]),j);cats=np.arange(len(schema['columns'][j]['categories'])+1)
   phi=fit_conditional(a,j,pred,-1,depth,SEED+j);rho=fit_conditional(b,j,pred,-1,depth,SEED+j)
   p=probabilities(phi,r,pred,cats);q=probabilities(rho,r,pred,cats)
   rr=float(np.abs(p-q).sum(axis=1).mean()/2)
   for method in METHODS:
    psi=fit_conditional(pools[method][:nf],j,pred,-1,depth,SEED+j)
    generated=probabilities(psi,r,pred,cats)
    details.append({'depth':depth,'column':train.columns[j],'method':method,'fit_rows_per_model':nf,
      'test_context_rows':len(r),'real_real_conditional_tv':rr,
      'real_synthetic_conditional_tv':float(np.abs(p-generated).sum(axis=1).mean()/2)})
   if j%100==0:print(dataset,'baseline depth',depth,'column',j,flush=True)
 df=pd.DataFrame(details);df.to_csv(out/'conditional_real_baseline_by_column.csv',index=False)
 result['baseline_completion']={'conditional_fit_rows_per_model':nf,'conditional_context_rows':len(r),
  'real_fit_a_training_partition_rows_0based':a_ids.tolist(),'real_fit_b_training_partition_rows_0based':b_ids.tolist(),
  'seed':SEED+3000,'conditional_models_disjoint_training_rows':True,
  'joint_table_comparison_rows_per_side':result['matched_table_rows_per_side'],
  'original_full_fit_rows':len(t),'original_full_synthetic_rows':result['synthetic_rows']}
 for depth in [8,4]:
  sub=df[df.depth==depth]
  result['controls'][f'Dcond_disjoint_real_depth{depth}']=summarize(sub[sub.method==METHODS[0]].real_real_conditional_tv)
  for method in METHODS:result['methods'][method][f'Dcond_matched_fit_depth{depth}']=summarize(sub[sub.method==method].real_synthetic_conditional_tv)
 (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 path=out/'summary_full_sample.csv'
 if not path.exists():path.write_bytes((out/'summary.csv').read_bytes())
 original=pd.read_csv(path);rows=[];provenance=[]
 for record in original.to_dict(orient='records'):
  label=record['metric'];control=record['real_real_control']
  if 'full-output TV:' in label:
   # Existing, exact sample-size-matched scores and controls replace this display.
   continue
  if label=='Probability-table cosine distance (equal order weights)':continue
  if label.startswith('Conditional TV Dcond: depth '):
   depth=int(label.rsplit(' ',1)[1]);record['metric']=f'Conditional TV Dcond: depth {depth}, equal disjoint fit n={nf}'
   record['real_real_control']=result['controls'][f'Dcond_disjoint_real_depth{depth}']['mean']
   for m in METHODS:record[m]=result['methods'][m][f'Dcond_matched_fit_depth{depth}']['mean']
   kind='measured: independent equal-count real conditional fits';count=nf
  elif label.startswith('Real–synthetic NCD: '):
   codec=label.rsplit(' ',1)[1];record['metric']=f'Real–candidate NCD: {codec}'
   record['real_real_control']=result['methods'][METHODS[0]][f'compression_{codec}']['real_real_ncd']['mean']
   kind='measured: real candidate is disjoint real comparison sample';count=result['compression_rows_per_side']
  else:
   kind='reference normalization convention' if label.startswith(('Signed MAP gap','MAP retention','Signed compression adequacy error')) else 'measured real reference or matched real–real comparison'
   count=(result['compression_rows_per_side'] if ('NCD' in label or 'compression adequacy' in label) else (result['matched_table_rows_per_side'] if ('matched TV' in label or label=='Probability-table cosine distance: matched') else result['reference_rows']))
  assert not pd.isna(record['real_real_control']),label
  rows.append(record);provenance.append({'metric':record['metric'],'baseline_type':kind,'sample_or_fitting_rows':count})
 summary=pd.DataFrame(rows);summary.to_csv(out/'summary.csv',index=False)
 pd.DataFrame(provenance).to_csv(out/'real_baseline_provenance.csv',index=False)
 text=[f'# {dataset.upper()}: complete real-baseline comparisons','',
  f'All comparison rows have a computed real reference/baseline or an explicitly defined normalization reference. Joint TV and cosine use **{result["matched_table_rows_per_side"]} records per side**, for both real–real and real–synthetic. Conditional TV uses **{nf} fitting records per model** and all {len(r)} excluded test contexts; its two real models use disjoint training subsets. MAP and novelty retain the full held-out evaluation.','',
  '[Original full-sample table](summary_full_sample.csv) preserves the earlier larger-sample results, including cells that are genuinely unavailable at that sample size. [Baseline provenance](real_baseline_provenance.csv) defines each completed cell. [Protocol](../real_baseline_protocol.md).','',
  '| Metric | Synthpop | Chow–Liu hybrid | CTAB-GAN | Real reference / baseline |','| --- | ---: | ---: | ---: | ---: |']
 for row in rows:text.append('| '+row['metric']+' | '+' | '.join(f'{row[k]:.6f}' for k in METHODS+['real_real_control'])+' |')
 text+=['','Zero signed gaps/errors and unit MAP retention in the real column are normalization conventions, not newly observed zero-variance comparisons. Real–candidate NCD uses the measured real–real NCD as the real candidate value. Primary larger-sample joint/conditional values are not silently given smaller-sample baselines; they remain in the original full-sample archive.','']
 (out/'README.md').write_text('\n'.join(text))
 print(dataset,'completed real-baseline panel',flush=True)
