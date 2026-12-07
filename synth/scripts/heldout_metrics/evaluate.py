"""Held-out AJE2 panel: train-only generators and excluded test reference."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validate_gss_synthetic import read
from generate_draws import ROOT, CONFIGS, B
from metrics import (summarize, select_tables, table_distance, nearest, ncd,
                     fit_conditional, probabilities, alignment, context_hash, coverage)
METHODS = ['synthpop', 'chow_liu_hybrid', 'ctab_gan']
SEED = 20261117

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def encode(frame, vocab):
    return np.column_stack([np.searchsorted(v, frame[c]) for c,v in zip(frame, vocab)]).astype(np.int32)

def export_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')

def evaluate(dataset):
    started = time.time()
    source, folder, prefix = CONFIGS[dataset]
    out = ROOT/'heldout_metrics'/dataset
    real = read(ROOT/source)
    frames = {m: read(ROOT/folder/f'{prefix}_{m}.csv') for m in METHODS}
    pool_frames = {m: read(out/'additional_draws'/f'{m}.csv.gz') for m in METHODS}
    vocab = [np.unique(real[c]) for c in real]  # evaluation grids only, never fitted models
    sizes = np.array([len(v) for v in vocab], dtype=np.int64)
    missing = [int(np.searchsorted(v, '')) if '' in v else -1 for v in vocab]
    violations = {}
    for m, y in frames.items():
        assert list(y)==list(real) and len(y)==len(real)-len(real)//2
        violations[m] = sum(int((~y[c].isin(real[c])).sum()) for c in real)
        assert violations[m]==0, 'Unexpected category requires an extended shared grid'
        assert list(pool_frames[m])==list(real)
        assert all(set(pool_frames[m][c])<=set(real[c]) for c in real)
    x = encode(real, vocab)
    syn = {m: encode(y, vocab) for m,y in frames.items()}
    pools = {m: encode(y, vocab) for m,y in pool_frames.items()}
    n,p=x.shape
    perm = np.random.default_rng(SEED).permutation(n)
    train_ids, ref_ids=perm[:n//2], perm[n//2:]
    t,r=x[train_ids],x[ref_ids]
    nt=len(t); ne=len(r); hj=len(r)//2; hc=min(128,hj)
    training_frame=real.iloc[train_ids];testing_frame=real.iloc[ref_ids]
    model_vocab=[np.unique(training_frame[c]) for c in real]
    def model_encode(frame):
        result=[]
        for c,v in zip(frame,model_vocab):
            codes=np.searchsorted(v,frame[c].to_numpy())
            codes[~frame[c].isin(v).to_numpy()]=len(v)
            result.append(codes)
        return np.column_stack(result).astype(np.int32)
    mt=model_encode(training_frame); mr=model_encode(testing_frame)
    msyn={m:model_encode(y) for m,y in frames.items()}
    mpools={m:model_encode(y) for m,y in pool_frames.items()}
    for m,y in frames.items():
        assert all(set(y[c])<=set(training_frame[c]) for c in real), 'Generator escaped training schema'
    export_json(out/'training_schema.json',{'columns':[{'name':str(c),'categories':v.tolist(),'unknown_code':len(v)} for c,v in zip(real,model_vocab)],'unknown_policy':'One reserved unknown code per column for conditional evaluation and compression; raw categories retained separately for probability tables and novelty.'})
    split=np.random.default_rng(SEED+1).permutation(len(r))
    ra,rb=r[split[:hj]],r[split[hj:2*hj]]
    syn_ids=np.random.default_rng(SEED+2).permutation(ne)[:hj]
    assert all(len(y)==nt+B*hc for y in pools.values())
    export_json(out/'selection.json', {
        'seed':SEED,'evaluator_training_source_rows_0based':train_ids.tolist(),
        'evaluator_reference_source_rows_0based':ref_ids.tolist(),
        'matched_reference_a_source_rows_0based':ref_ids[split[:hj]].tolist(),
        'matched_reference_b_source_rows_0based':ref_ids[split[hj:2*hj]].tolist(),
        'matched_synthetic_rows_0based':syn_ids.tolist(),
        'additional_draw_conditional_fit_range_0based':[0,nt],
        'additional_draw_compression_range_0based':[nt,nt+B*hc]})
    result={'dataset':dataset,'source':source,'source_sha256':digest(ROOT/source),
            'source_rows':n,'training_rows':nt,'synthetic_rows':ne,'columns':p,'evaluator_train_rows':nt,'reference_rows':len(r),
            'matched_table_rows_per_side':hj,'compression_rows_per_side':hc,
            'status':'held-out: test rows excluded from generator fitting, evaluator fitting and fixed hyperparameter selection','held_out_from_generator_fitting':True,
            'methods':{m:{'synthetic_output_sha256':digest(ROOT/folder/f'{prefix}_{m}.csv'),
                          'support_violation_cells':violations[m]} for m in METHODS},'controls':{}}
    summary_rows=[]
    def record(metric, vals, control=None):
        summary_rows.append({'metric':metric,'real_real_control':control,**vals})
    # One-sided record proximity uses every committed generated row.
    print(dataset,'novelty',flush=True)
    novelty={}; novelty_half={}
    rr_novel=nearest(r,t)
    result['controls']['novelty_real_reference_vs_evaluator_training']={k:v for k,v in rr_novel.items() if k!='row_novelty'}
    for m,y in syn.items():
        novelty[m]=nearest(y,t)
        novelty_half[m]=novelty[m]
        result['methods'][m]['novelty_vs_full_generator_training']={k:v for k,v in novelty[m].items() if k!='row_novelty'}
        result['methods'][m]['novelty_vs_evaluator_training']={k:v for k,v in novelty_half[m].items() if k!='row_novelty'}
    record('Nearest-generator-training similarity (all generated rows)',{m:novelty[m]['mean_nearest_similarity'] for m in METHODS},rr_novel['mean_nearest_similarity'])
    for stat in ['mean','median','p95','max']:
        record(f'Row novelty vs generator training: {stat}',{m:novelty[m]['novelty'][stat] for m in METHODS},rr_novel['novelty'][stat])
    record('Exact generator-training match fraction',{m:novelty[m]['exact_match_fraction'] for m in METHODS},rr_novel['exact_match_fraction'])
    record('Novelty vs evaluator-training pool (same pool control)',{m:novelty_half[m]['novelty']['mean'] for m in METHODS},rr_novel['novelty']['mean'])
    # Full-output tables and a separate size-matched split-reference panel.
    print(dataset,'probability tables',flush=True)
    table_sets={1:[(j,) for j in range(p)],2:select_tables(p,2,2000,SEED+3),3:select_tables(p,3,1000,SEED+4)}
    export_json(out/'tables_selected.json',{str(order):[[str(real.columns[j]) for j in cols] for cols in tables] for order,tables in table_sets.items()})
    table_rows=[]; cos_orders={m:[] for m in METHODS}; cos_matched={m:[] for m in METHODS}; cos_control=[]
    for order,tables in table_sets.items():
        metric={m:[] for m in METHODS}; matched={m:[] for m in METHODS}; baseline=[]
        cos={m:[] for m in METHODS}; cosm={m:[] for m in METHODS}; cosb=[]
        sparse={m:[] for m in METHODS}
        for cols in tables:
            base=table_distance(ra,rb,cols,sizes)
            baseline.append(base['tv']); cosb.append(base['cosine'])
            for m in METHODS:
                full=table_distance(r,syn[m],cols,sizes)
                match=table_distance(ra,syn[m][syn_ids],cols,sizes)
                metric[m].append(full['tv']); matched[m].append(match['tv'])
                cos[m].append(full['cosine']); cosm[m].append(match['cosine']); sparse[m].append(full['sparse_table'])
                table_rows.append({'order':order,'variables':json.dumps([str(real.columns[j]) for j in cols]),'method':m,
                    'full_tv':full['tv'],'full_cosine':full['cosine'],
                    'matched_tv':match['tv'],'matched_cosine':match['cosine'],
                    'real_real_matched_tv':base['tv'],'real_real_matched_cosine':base['cosine'],
                    'possible_cells':int(np.prod(sizes[list(cols)])),
                    'observed_union_cells':full['observed_union_cells'],
                    'pooled_cells_lt5_fraction':full['pooled_cells_lt5_fraction'],
                    'has_pooled_cell_lt5':full['sparse_table'],
                    'matched_pooled_cells_lt5_fraction':match['pooled_cells_lt5_fraction'],
                    'real_real_pooled_cells_lt5_fraction':base['pooled_cells_lt5_fraction']})
        result['controls'][f'D{order}_matched']=summarize(baseline)
        for m in METHODS:
            result['methods'][m][f'D{order}_full']=summarize(metric[m])
            result['methods'][m][f'D{order}_matched']=summarize(matched[m])
            result['methods'][m][f'D{order}_sparse_table_fraction']=float(np.mean(sparse[m]))
            cos_orders[m].append(float(np.mean(cos[m])))
            cos_matched[m].append(float(np.mean(cosm[m])))
        cos_control.append(float(np.mean(cosb)))
        for stat in ['mean','median','p95','max']:
            record(f'D{order} full-output TV: {stat}',{m:summarize(metric[m])[stat] for m in METHODS})
            record(f'D{order} matched TV: {stat}',{m:summarize(matched[m])[stat] for m in METHODS},summarize(baseline)[stat])
    pd.DataFrame(table_rows).to_csv(out/'table_distances.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    for m in METHODS:
        result['methods'][m]['Dcos_full']=float(np.mean(cos_orders[m]))
        result['methods'][m]['Dcos_matched']=float(np.mean(cos_matched[m]))
        result['methods'][m]['Dcos_by_order_full']=cos_orders[m]
    record('Probability-table cosine distance (equal order weights)',{m:float(np.mean(cos_orders[m])) for m in METHODS})
    record('Probability-table cosine distance: matched',{m:float(np.mean(cos_matched[m])) for m in METHODS},float(np.mean(cos_control)))
    # Coordinate-wise real and synthetic conditional evaluators on the same contexts.
    print(dataset,'conditional evaluators',flush=True)
    combined=np.vstack([x]+[pools[m][:nt] for m in METHODS])
    totals, contributions=context_hash(combined)
    per_column=[]; scores_by_depth={}
    for depth in [8,4]:
        sums={'real':np.zeros(len(r)),**{m:np.zeros(ne) for m in METHODS}}
        counts={'real':np.zeros(len(r)),**{m:np.zeros(ne) for m in METHODS}}
        cond={m:[] for m in METHODS}; cal=[]
        for j in range(p):
            predictors=np.delete(np.arange(p),j)
            cats=np.arange(len(model_vocab[j])+1)
            # Blank is a modeled category; it is excluded only from MAP target scores.
            phi=fit_conditional(mt,j,predictors,-1,depth,SEED+j)
            pr=probabilities(phi,mr,predictors,cats)
            a,_=alignment(pr,mr[:,j],cats,-1);valid=r[:,j]!=missing[j];a[~valid]=0;sums['real']+=a;counts['real']+=valid
            empirical=np.bincount(mr[:,j],minlength=len(cats))/len(r)
            calibration=float(np.abs(pr.mean(axis=0)-empirical).sum()/2); cal.append(calibration)
            real_cov=coverage(totals,contributions[j],train_ids,ref_ids) if depth==8 else None
            for mi,m in enumerate(METHODS):
                ps=probabilities(phi,msyn[m],predictors,cats)
                a,_=alignment(ps,msyn[m][:,j],cats,-1);valid=syn[m][:,j]!=missing[j];a[~valid]=0;sums[m]+=a;counts[m]+=valid
                psi=fit_conditional(mpools[m][:nt],j,predictors,-1,depth,SEED+j)
                pq=probabilities(psi,mr,predictors,cats)
                distance=float(np.abs(pr-pq).sum(axis=1).mean()/2);cond[m].append(distance)
                syn_train_ids=np.arange(n+mi*nt,n+(mi+1)*nt)
                syn_cov=coverage(totals,contributions[j],syn_train_ids,ref_ids) if depth==8 else None
                per_column.append({'depth':depth,'column':str(real.columns[j]),'method':m,
                    'conditional_tv':distance,'evaluator_marginal_calibration_tv':calibration,
                    'real_context_128bit_hash_coverage':real_cov,'synthetic_context_128bit_hash_coverage':syn_cov,
                    'real_training_categories':len(np.unique(t[:,j])),
                    'synthetic_training_categories':len(np.unique(pools[m][:nt,j])),
                    'schema_categories':len(cats),'test_unknown_target_fraction':float(np.mean(mr[:,j]==len(model_vocab[j]))),
                    'reference_target_category_unseen_real_fit_fraction':float((~np.isin(r[:,j],t[:,j])).mean()),
                    'reference_target_category_unseen_synthetic_fit_fraction':float((~np.isin(r[:,j],pools[m][:nt,j])).mean()),
                    'blank_reference_target_fraction':float(np.mean(r[:,j]==missing[j]))})
                del ps,pq,psi
            if j%100==0: print(dataset,'depth',depth,'column',j,'/',p,flush=True)
        scored={key:np.divide(sums[key],counts[key],out=np.full_like(sums[key],np.nan),where=counts[key]>0) for key in sums}
        scores_by_depth[depth]=scored
        reference=float(np.nanmean(scored['real']))
        result['controls'][f'MAP_depth{depth}']=reference
        result['controls'][f'calibration_depth{depth}']=summarize(cal)
        for m in METHODS:
            mean=float(np.nanmean(scored[m]));gap=mean-reference
            result['methods'][m][f'MAP_depth{depth}']={'mean':mean,'gap':gap,'retention':mean/reference,'row_scores':summarize(scored[m]),'unscorable_rows':int(np.isnan(scored[m]).sum())}
            result['methods'][m][f'Dcond_depth{depth}']=summarize(cond[m])
        record(f'MAP alignment: depth {depth}',{m:float(np.nanmean(scored[m])) for m in METHODS},reference)
        record(f'Signed MAP gap: depth {depth}',{m:float(np.nanmean(scored[m]))-reference for m in METHODS},0.0)
        record(f'MAP retention ratio: depth {depth}',{m:float(np.nanmean(scored[m]))/reference for m in METHODS},1.0)
        record(f'Conditional TV Dcond: depth {depth}',{m:float(np.mean(cond[m])) for m in METHODS})
        record(f'Evaluator marginal calibration TV: depth {depth}',{m:float(np.mean(cal)) for m in METHODS},float(np.mean(cal)))
    pd.DataFrame(per_column).to_csv(out/'conditional_by_column.csv',index=False)
    row_records=[]
    for m in METHODS:
        for j in range(ne):
            row_records.append({'method':m,'synthetic_row_0based':j,
                'map_depth8':scores_by_depth[8][m][j],'map_depth4':scores_by_depth[4][m][j],
                'novelty_full_generator_training':novelty[m]['row_novelty'][j],
                'novelty_evaluator_training':novelty_half[m]['row_novelty'][j]})
    pd.DataFrame(row_records).to_csv(out/'record_scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame({'source_row_0based':ref_ids,'map_depth8':scores_by_depth[8]['real'],'map_depth4':scores_by_depth[4]['real'],
                  'novelty_evaluator_training':rr_novel['row_novelty']}).to_csv(out/'real_reference_scores.csv',index=False)
    # Fresh generator draws, never reused for synthetic conditional fitting.
    print(dataset,'compression',flush=True)
    compression_rows=[]
    for iteration in range(B):
        rng=np.random.default_rng(SEED+100+iteration)
        order=rng.permutation(len(r));aa=mr[order[:hc]];bb=mr[order[hc:2*hc]]
        aa=aa[rng.permutation(hc)];bb=bb[rng.permutation(hc)]
        for compressor in ['lzma','bz2']:
            base,base_ab,base_ba=ncd(aa,bb,compressor)
            for m in METHODS:
                fresh=mpools[m][nt+iteration*hc:nt+(iteration+1)*hc]
                fresh=fresh[np.random.default_rng(SEED+1000+iteration).permutation(hc)]
                generated,gen_ab,gen_ba=ncd(aa,fresh,compressor)
                compression_rows.append({'iteration':iteration,'compressor':compressor,'method':m,'h':hc,
                    'real_real_ncd':base,'real_synthetic_ncd':generated,'adequacy_error':generated-base,
                    'real_real_ncd_ab':base_ab,'real_real_ncd_ba':base_ba,
                    'real_synthetic_ncd_ab':gen_ab,'real_synthetic_ncd_ba':gen_ba,
                    'adequacy_error_ab':gen_ab-base_ab,'adequacy_error_ba':gen_ba-base_ba})
    comp=pd.DataFrame(compression_rows);comp.to_csv(out/'compression_iterations.csv',index=False)
    for compressor in ['lzma','bz2']:
        subset=comp[comp.compressor==compressor]
        for key,label in [('real_real_ncd','Real–real NCD baseline'),('real_synthetic_ncd','Real–synthetic NCD'),('adequacy_error','Signed compression adequacy error')]:
            values={m:float(subset[subset.method==m][key].mean()) for m in METHODS}
            record(f'{label}: {compressor}',values,float(subset[subset.method==METHODS[0]].real_real_ncd.mean()) if key=='real_real_ncd' else (0.0 if key=='adequacy_error' else None))
        for m in METHODS:
            section=subset[subset.method==m]
            result['methods'][m][f'compression_{compressor}']={key:summarize(section[key]) for key in ['real_real_ncd','real_synthetic_ncd','adequacy_error','adequacy_error_ab','adequacy_error_ba']}
    result['seconds']=time.time()-started
    export_json(out/'results.json',result)
    summary=pd.DataFrame(summary_rows);summary.to_csv(out/'summary.csv',index=False)
    def fmt(value):
        return '—' if value is None or pd.isna(value) else f'{value:.6f}'
    lines=[f'# {dataset.upper()}: AJE2 metric results','',
      '**Held-out evaluation: generators and conditional evaluators use only the training partition. Test rows are excluded from all fitting.**','',
      f'All {ne:,} newly generated rows per method are scored against {ne:,} excluded test rows. The shared training partition contains {nt:,} rows. Matched tables use {hj} rows per side from the evaluator-reference partition; compression uses {hc} rows per side over {B} iterations.','',
      'See [protocol](../protocol.md) for equations, evaluation choices, limitations, reproduction and artifact definitions. A dash means the control does not apply; a numerical zero is an actual computed value.','',
      '| Metric | Synthpop | Chow–Liu hybrid | CTAB-GAN | Real–real control |','| --- | ---: | ---: | ---: | ---: |']
    for row in summary_rows:
        lines.append('| '+row['metric']+' | '+' | '.join(fmt(row[m]) for m in METHODS)+' | '+fmt(row['real_real_control'])+' |')
    lines+=['','The novelty controls compare excluded test rows with the same training pool used to score synthetic records. Generator and evaluator training pools coincide by design; the two reported synthetic novelty quantities are therefore equal. Calibration TV belongs to the shared real evaluator and repeats across methods.','',
            'No compression adequacy tolerance was specified before inspecting these comparisons. Signed errors are retained and no pass/fail adequacy claim is made. Negative compression error can reflect reuse or reduced diversity. MAP gaps and retention are not objectives to maximize.','',
            'Detailed results: [JSON](results.json), [CSV table](summary.csv), [conditional columns](conditional_by_column.csv), [compression iterations](compression_iterations.csv), [selected probability tables](tables_selected.json). Largest table discrepancies are retained in the compressed `table_distances.csv.gz`, sortable by method and `full_tv`.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print(dataset,'complete',result['seconds'],flush=True)
