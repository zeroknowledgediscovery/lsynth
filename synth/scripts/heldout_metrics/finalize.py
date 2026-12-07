"""Finalize held-out tables and fixed-record compression order sensitivity."""
import json
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from generate_draws import ROOT, CONFIGS
from metrics import ncd, summarize
from evaluate import METHODS, SEED
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from validate_gss_synthetic import read

def known_encode(frame,schema):
    columns=[]
    for c,item in zip(frame,schema['columns']):
        mapping={v:i for i,v in enumerate(item['categories'])}
        columns.append(frame[c].map(mapping).fillna(item['unknown_code']).to_numpy(dtype=np.int32))
    return np.column_stack(columns)

def finalize(dataset):
    out=ROOT/'heldout_metrics'/dataset
    result=json.loads((out/'results.json').read_text())
    result['training_sha256']=hashlib.sha256((ROOT/'heldout_runs'/dataset/'training.csv').read_bytes()).hexdigest()
    result['testing_sha256']=hashlib.sha256((ROOT/'heldout_runs'/dataset/'testing.csv').read_bytes()).hexdigest()
    schema=json.loads((out/'training_schema.json').read_text())
    (out/'encoding.json').write_text(json.dumps({**schema,'compression_serialization':'uint16 little-endian, row-major, framed by uint64 byte count'},indent=2)+'\n')
    r=known_encode(read(ROOT/'heldout_runs'/dataset/'testing.csv'),schema)
    h=result['compression_rows_per_side']; nt=result['training_rows']
    rng=np.random.default_rng(SEED+100);order=rng.permutation(len(r))
    aa,bb=r[order[:h]],r[order[h:2*h]]
    fresh={m:known_encode(read(out/'additional_draws'/f'{m}.csv.gz'),schema)[nt:nt+h] for m in METHODS}
    rows=[]
    for permutation in range(5):
        rng=np.random.default_rng(SEED+2000+permutation)
        a,b=aa[rng.permutation(h)],bb[rng.permutation(h)];so=rng.permutation(h)
        for codec in ['lzma','bz2']:
            baseline,_,_=ncd(a,b,codec)
            for m in METHODS:
                generated,ab,ba=ncd(a,fresh[m][so],codec)
                rows.append({'method':m,'compressor':codec,'permutation':permutation,
                    'real_real_ncd':baseline,'real_synthetic_ncd':generated,'adequacy_error':generated-baseline,
                    'synthetic_ncd_ab':ab,'synthetic_ncd_ba':ba})
    df=pd.DataFrame(rows);df.to_csv(out/'compression_order_sensitivity.csv',index=False)
    for (codec,m),group in df.groupby(['compressor','method']):
        values=group.adequacy_error
        result['methods'][m][f'compression_fixed_record_order_sensitivity_{codec}']={**summarize(values),'min':float(values.min()),'range':float(values.max()-values.min())}
    tables=pd.read_csv(out/'table_distances.csv.gz')
    tables.sort_values('full_tv',ascending=False).groupby(['method','order'],sort=False).head(10).to_csv(out/'largest_table_discrepancies.csv',index=False)
    tables.groupby(['method','order']).agg(tables=('full_tv','size'),
       fraction_with_observed_pooled_cell_lt5=('has_pooled_cell_lt5','mean'),
       mean_pooled_cells_lt5_fraction=('pooled_cells_lt5_fraction','mean'),
       mean_matched_pooled_cells_lt5_fraction=('matched_pooled_cells_lt5_fraction','mean'),
       mean_real_real_pooled_cells_lt5_fraction=('real_real_pooled_cells_lt5_fraction','mean')).to_csv(out/'sparsity_summary.csv')
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    p=out/'README.md';text=p.read_text().split('\n## Additional diagnostics')[0]
    text+='\n## Additional diagnostics\n\n[Fixed-record compression order sensitivity](compression_order_sensitivity.csv), [largest table discrepancies](largest_table_discrepancies.csv), [sparse-cell summary](sparsity_summary.csv), and [training-only schema](training_schema.json) accompany the table.\n'
    p.write_text(text)
    return result
