"""Reproduce first, export explicitly unscored variants second. No model training."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .inputs import ARTIFACTS,acquire,aligned,competition,dump,sha
from .zones import audit,FEATURES
from .recipes import monya_v8,dennis_v52,clipped_continuation,zone_bottom,displacement,percentile
from .debug import logged,phase,event


def export(path,ids,score):
    d=pd.DataFrame({'id':np.asarray(ids),'is_fraud':score})
    if not d.id.is_unique or not np.isfinite(score).all() or not ((score>=0)&(score<=1)).all():raise ValueError('Invalid export')
    # Same default float rendering and LF as the original Kaggle exports.
    d.to_csv(path,index=False,lineterminator='\n')
    reread=pd.read_csv(path,float_precision='round_trip')
    assert np.array_equal(reread.id,ids) and np.array_equal(rankdata(reread.is_fraud),rankdata(score))
    return dict(file=path.name,sha256=sha(path),rows=len(d),unique_scores=len(np.unique(score)),rank_roundtrip_equal=True)


def _run(cfg):
    root=Path(cfg['input_root']);out=Path(cfg['out']);out.mkdir(parents=True,exist_ok=True)
    comp=competition(root,cfg.get('competition_root'))
    event('COMPETITION_FOUND',root=str(comp))
    train=pd.read_csv(comp/'train.csv',usecols=['id','is_fraud']+FEATURES)
    test=pd.read_csv(comp/'test.csv',usecols=['id']+FEATURES);sample=pd.read_csv(comp/'sample_submission.csv')
    assert len(train)==699960 and len(sample)==299984,'Use full original competition CSV'
    assert test.id.is_unique and sample.id.is_unique and set(test.id)==set(sample.id)
    test=test.set_index('id').loc[sample.id].reset_index()
    report,tr_masks,te_masks=audit(train,test);dump(out/'zone_audit.json',report)
    event('ZONE_AUDIT',report=report)
    print('ZONE AUDIT',json.dumps(report,indent=2),flush=True)
    if report['union']['train_frauds']:
        raise ValueError('Published zero-zone assertion failed on supplied train; stopping before applying hard zone rule')
    keys=['ag','ac','a4','mz','monya6','monya8','dennis52']
    with phase('resolve pinned public inputs'):
        paths=acquire(root,out,keys,cfg.get('download_public_inputs',False))
    scores={k:aligned(p,sample.id.to_numpy()) for k,p in paths.items()}
    provenance={k:dict(**ARTIFACTS[k],local_path=str(p),actual_sha256=sha(p)) for k,p in paths.items()}
    dump(out/'resolved_inputs.json',provenance);event('INPUTS_HASHED',inputs=provenance)
    zone=te_masks['union']
    monya=monya_v8(scores['ag'],scores['a4'],scores['mz'],zone)
    dennis,cap=dennis_v52(scores['monya6'],scores['mz'])
    mz,mzcap=clipped_continuation(scores['ag'],scores['ac'],zone)
    predictions=dict(monya_v8=monya,dennis_v52=dennis,mz_continuation=mz)
    expected={'monya_v8':'monya8','dennis_v52':'dennis52','mz_continuation':'mz'}
    manifests=[];verification={}
    for name,score in predictions.items():
        manifest=export(out/f'submission_{name}_reproduced.csv',sample.id.to_numpy(),score);manifests.append(manifest)
        reference=scores[expected[name]]
        same_ranks=bool(np.array_equal(rankdata(score),rankdata(reference)))
        record=dict(rank_equal=same_ranks,byte_equal=manifest['sha256']==ARTIFACTS[expected[name]]['sha256'],
            max_probability_difference=float(np.max(abs(score-reference))),expected_sha256=ARTIFACTS[expected[name]]['sha256'],actual_sha256=manifest['sha256'])
        verification[name]=record;print('REPRODUCTION',name,record,flush=True)
        event('REPRODUCTION_CHECK',recipe=name,**record)
    dump(out/'reproduction_checks.json',verification)
    # Do not call a close-but-different ranking an exact reproduction.
    if cfg.get('strict_reproduction',True) and not all(r['rank_equal'] for r in verification.values()):
        raise AssertionError('Source ranking mismatch. Read reproduction_checks.json; no main CSV selected.')
    choices={'dennis_v52':'submission_dennis_v52_reproduced.csv','monya_v8':'submission_monya_v8_reproduced.csv','mz_continuation':'submission_mz_continuation_reproduced.csv'}
    main=cfg.get('main_recipe','dennis_v52');assert main in choices
    shutil.copyfile(out/choices[main],out/'submission.csv')
    variants={}
    if cfg.get('export_variants',True):
        # Each variant alters one hypothesis; no test-label or public-score search.
        variants['dennis_reapply_zones']=dennis_v52(scores['monya6'],scores['mz'],zone=zone)[0]
        variants['dennis_alpha005']=dennis_v52(scores['monya6'],scores['mz'],alpha=.05)[0]
        variants['dennis_clip090']=dennis_v52(scores['monya6'],scores['mz'],quantile=.90)[0]
        variants['dennis_tail15']=dennis_v52(scores['monya6'],scores['mz'],tail_scale=1.5)[0]
        variants['monya8_alpha035']=monya_v8(scores['ag'],scores['a4'],scores['mz'],zone,alpha=.35)
        variants['monya8_dennis_half_zone']=zone_bottom(.5*percentile(monya)+.5*percentile(dennis),zone)
        folder=out/'experiments';folder.mkdir(exist_ok=True)
        for name,score in variants.items():
            if np.array_equal(rankdata(score),rankdata(dennis)):continue
            manifests.append(export(folder/f'submission_{name}.csv',sample.id.to_numpy(),score))
    changes={name:displacement(score,dennis) for name,score in variants.items()}
    for record in changes.values():record['exported']=record['changed']>0
    dump(out/'variant_diagnostics.json',dict(reference='dennis_v52',variants=changes,
        selection='No variant selected as improved; main remains the configured reproduced recipe',public_auc=None))
    dump(out/'input_manifest.json',dict(artifacts=provenance,competition={n:sha(comp/n) for n in ['train.csv','test.csv','sample_submission.csv']},
        runtime_LLM_calls=False,upstream_contains_language_model_predictions=True,upstream_uses_public_leaderboard_fit=True,
        all_training_models_recreated=False))
    dump(out/'submission_manifest.json',dict(files=manifests,main_recipe=main,main_sha256=sha(out/'submission.csv'),
        source_recipe='Reimplemented mathematical postprocessing using exact public CSV bytes',
        dennis_cap=cap,mz_cap=mzcap,public_auc=None,variant_auc=None))
    dump(out/'status.json',dict(status='COMPLETE',revision='rank-v7.0',main_recipe=main,
        exact_ranking_checks=all(r['rank_equal'] for r in verification.values()),new_model_training=False,public_auc=None))
    print('COMPLETE',out/'submission.csv',flush=True)
    return verification


def run(cfg):
    with logged(cfg['out'],'V7 reproduction',cfg):
        with phase('load, audit and reproduce'):
            return _run(cfg)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text());run(cfg)


if __name__=='__main__':main()
