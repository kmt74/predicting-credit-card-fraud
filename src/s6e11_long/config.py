import os
from s6e11_v6.core import config as old_config


def config(smoke=False):
    c=old_config(smoke)
    c.update(revision='long-1.0',threads=min(2,max(1,(os.cpu_count() or 2)//2)),
        outer_folds=2 if smoke else 3,base_folds=2 if smoke else 3,
        model_seeds=[20] if smoke else [20,100],max_new=2 if smoke else 3,
        local_trials=1 if smoke else 4,local_seconds=30 if smoke else 900,
        screen_rounds=14 if smoke else 1600,tree_rounds=24 if smoke else 12000,
        tree_patience=5 if smoke else 300,screen_seconds=180 if smoke else 7200,
        broad_seconds=120 if smoke else 14400,final_reserve_hours=0 if smoke else 8,
        meta_rows=800 if smoke else 40000,meta_inner_folds=2 if smoke else 3,
        ces_bags=2 if smoke else 20,ces_steps=3 if smoke else 25,ces_rows=500 if smoke else 6000,
        pair_search=500 if smoke else 200000,pair_final=1500 if smoke else 2000000,
        glm_iter=500 if smoke else 1000,sparse_iter=600 if smoke else 4000,
        ebm_rounds=12 if smoke else 5000,ebm_bags=1 if smoke else 8,
        hpo_round_confirm=1 if smoke else 3,learning_curves=not smoke,
        broad_trials={'M0':1 if smoke else 18,'M1':1 if smoke else 12,'M2':1 if smoke else 18,
            'M3':1 if smoke else 48,'M4':1 if smoke else 32,'M5':1 if smoke else 32,
            'M6':1 if smoke else 12,'M7':1 if smoke else 4},
        family_seconds={'M0':2700,'M1':2700,'M2':2700,'M3':7200,'M4':7200,'M5':5400,'M6':1800,'M7':2700})
    return c


def recipes():
    def r(name,family,view,residual='none',weight=1.,keep=1.,ipw=False,hard=False):
        return dict(name=name,family=family,view=view,residual=residual,weight=weight,keep=keep,ipw=ipw,hard=hard)
    return [r('M0_legacy','M0','legacy'),r('M1_hierarchical','M1','hier'),r('M2_sparse','M2','sparse'),
        r('M3_residual','M3','hier','oof'),r('M4_native','M4','native'),
        r('M5_bce','M5','hier','oof'),r('M6_rank','M6','hier'),r('M7_ebm','M7','raw','oof'),
        r('M1_fixed_C','M1','hier'),r('M3_in_sample','M3','hier','in_sample'),
        r('M3_standalone','M3','hier'),r('M3_raw','M3','raw'),r('M4_encoded','M4','hier'),
        r('M3_weight2','M3','hier','oof',2.),r('M3_weight5','M3','hier','oof',5.),
        r('M3_neg50','M3','hier','oof',keep=.5),r('M3_neg25','M3','hier','oof',keep=.25),
        r('M3_neg25_ipw','M3','hier','oof',keep=.25,ipw=True),
        r('M3_hard_ipw','M3','hier','oof',keep=.2,ipw=True,hard=True),
        r('M3_random_matched_ipw','M3','hier','oof',keep=.28,ipw=True),r('M1_flat','M1','flat'),r('M1_transductive','M1','hier')]
