"""From the team's existing outputs to a logged, role-checked rank fusion."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from s6e11_rank_v7.debug import logged,phase,event
from s6e11_rank_v7.recipes import percentile
from .data import build_bank,dump,load,sha,labels
from .zones import learn,apply_rules
from .optimizer import nested,fit,predict,auc


def defaults():
    return dict(revision='own-rank-1.0',full=True,seed=2026,include_long=True,include_tabular=True,extra_roots=[],
        outer_folds=5,search_rows=25000,shortlist=3,correction_stages=2,stage_min_delta=.00002,
        alphas=[-.1,0.,.05,.1,.2,.35],quantiles=[.90,.95,.99],tails=[0.,3.],minimum_delta=.0001,
        zone_min_rows=1500,zone_max_upper=.001,zone_min_novel=200,max_zone_rules=4)


def export(path,ids,p):
    p=np.asarray(p,float);d=pd.DataFrame(dict(id=np.asarray(ids),is_fraud=p))
    assert d.id.is_unique and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    d.to_csv(path,index=False,float_format='%.17g')
    reread=pd.read_csv(path,float_precision='round_trip')
    assert np.array_equal(reread.id,ids) and np.array_equal(rankdata(p),rankdata(reread.is_fraud))
    return dict(file=path.name,sha256=sha(path),rows=len(d),rank_roundtrip_equal=True)


def _run(cfg):
    out=Path(cfg['out']);out.mkdir(parents=True,exist_ok=True)
    with phase('load own prediction banks and verify roles'):bank=build_bank(cfg)
    contract=dict(config={k:v for k,v in cfg.items() if k not in ['out','input_root','competition_root','v4_root','extra_roots','resume_from']},
        inputs=load(out/'input_manifest.json')['files'],
        source={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')})
    cp=out/'run_contract.json'
    if cp.exists():assert load(cp)==contract,'Inputs/source/config changed; use a new OUT for a new experiment'
    else:dump(cp,contract)
    train=bank['train_index'];roles=bank['roles'];names=bank['names'];families=bank['families']
    with phase('learn low-risk zones on FIT only'):
        zone_doc=learn(train.loc[roles['fit']],labels(train.loc[roles['fit'],'is_fraud']),cfg)
        dump(out/'frozen_fit_zones.json',zone_doc);zones={}
        audit={}
        for role in ['fit','select','audit']:
            zones[role]=apply_rules(train.loc[roles[role]],zone_doc['rules']);yy=labels(train.loc[roles[role],'is_fraud'])
            audit[role]=dict(rows=int(zones[role].sum()),frauds=int(yy[zones[role]].sum()))
        zones['test']=apply_rules(bank['test'],zone_doc['rules']);audit['test']=dict(rows=int(zones['test'].sum()),frauds=None)
        dump(out/'zone_audit.json',dict(**audit,learned_using='FIT only'));event('FIT_ZONES_FROZEN',rules=zone_doc['rules'],coverage=audit)
    frozen_path=out/'selection_frozen.json'
    if frozen_path.exists():
        frozen=load(frozen_path);event('SELECTION_REUSED',accepted=frozen['accepted'])
    else:
        with phase('nested SELECT correction search'):
            evidence,oof,baseline=nested(bank['S'],bank['yS'],names,families,zones['select'],
                bank['feature_groups'].loc[roles['select']].to_numpy(),cfg)
            dump(out/'nested_select_report.json',evidence)
            pd.DataFrame(dict(id=roles['select'],is_fraud=bank['yS'],nested_rank=oof,baseline_rank=baseline)).to_csv(out/'nested_select_predictions.csv',index=False)
        with phase('fit final correction on SELECT and freeze'):
            candidate=fit(bank['S'],bank['yS'],names,families,zones['select'],cfg,cfg['seed']+500)
            frozen=dict(accepted=evidence['accepted'],recipe=candidate if evidence['accepted'] else dict(steps=[]),challenger=candidate,
                names=names,families=families,nested_mean_delta=evidence['mean_delta'],nested_ci90=evidence['fold_t_ci90'],
                public_auc=None,producer_history='Base predictions and historical AUDIT reused; nested search evaluates only the new correction layer',
                test_regime='Previous full-data outputs; training-size shift relative to held-out remains a limitation')
            dump(frozen_path,frozen);event('SELECTION_FROZEN',**frozen)
    with phase('evaluate frozen choice on reused AUDIT'):
        report={}
        for role,values,yy in [('select',bank['S'],bank['yS']),('audit',bank['A'],bank['yA'])]:
            main=predict(values,names,families,zones[role],frozen['recipe'])
            challenger=predict(values,names,families,zones[role],frozen['challenger'])
            report[role]=dict(anchor_auc=auc(yy,values[:,0]),selected_auc=auc(yy,main),challenger_auc=auc(yy,challenger),
                standalone={n:auc(yy,values[:,j]) for j,n in enumerate(names)})
        dump(out/'evaluation.json',report);event('FROZEN_AUDIT_RESULT',**report['audit'])
    with phase('export own test predictions'):
        values=bank['T'];anchor=values[:,0];candidate=predict(values,names,families,zones['test'],frozen['challenger'])
        selected=predict(values,names,families,zones['test'],frozen['recipe'])
        main=percentile(selected) if frozen['accepted'] else anchor.copy()
        outputs={'submission.csv':main,'submission_anchor.csv':anchor,'submission_challenger.csv':percentile(candidate)}
        if zones['test'].any():
            raw=percentile(anchor)-2*zones['test'];outputs['submission_fit_zones_only.csv']=percentile(raw)
        manifest=[export(out/name,bank['sample'].id,p) for name,p in outputs.items()]
        dump(out/'submission_manifest.json',dict(files=manifest,accepted=frozen['accepted'],public_auc=None,
            origin='Own V4 and compatible own LONG/Tabular banks only',external_prediction_files=False,runtime_LLM=False,new_base_model_training=False))
        event('SUBMISSIONS_WRITTEN',files=manifest,main_policy='selected correction' if frozen['accepted'] else 'original own V4 anchor probabilities')
    return frozen


def run(cfg):
    out=Path(cfg['out']);out.mkdir(parents=True,exist_ok=True)
    # Copy only a trusted matching own-rank run. Never import public inputs or model weights.
    if cfg.get('resume_from') and not (out/'run_contract.json').exists():
        old=Path(cfg['resume_from']).resolve();assert old!=out.resolve() and (old/'run_contract.json').exists()
        shutil.copytree(old,out,dirs_exist_ok=True)
    with logged(out,'Own Rank Fusion',cfg):return _run(cfg)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    run(load(args.config))


if __name__=='__main__':main()
