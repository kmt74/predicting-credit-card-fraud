"""Exact public artifact identities. File names alone never select a source."""
import hashlib,json,os
from pathlib import Path
import numpy as np
import pandas as pd

ARTIFACTS={
 'ag':dict(ref='goodpjw2008/s6e11-board-model-realmlp-lb-0-95687',version='v50',file='submission.csv',sha256='5a2c6e7bacb74249d4c1ffce8f17195e2ba7f767cc898eeb54776863b6969f6a'),
 'ac':dict(ref='goodpjw2008/s6e11-board-model-realmlp-lb-0-95687',version='v50',file='submission_step_ac.csv',sha256='f3acc736909177529f34d3d314d0077d1eb0f31d392cdf2a0132fb4c377bd484'),
 'a4':dict(ref='asteriospanoras/s6e11-lb-0-95552-will-the-top-survive-private',version='v51',file='submission.csv',sha256='d9aaa3ad8cde64fc147d58a65b0cf8c649e2624f956fb3ad70b747b33d3e232a'),
 'mz':dict(ref='mzishran/credit-card-fraud-a-clipped-rank-walkthrough',version='v8',file='submission.csv',sha256='672aad3025cf08ca379bca8790d1211c5adb7eaaa3462e4896072c0b93a26271'),
 'monya6':dict(ref='monya1/s6e11-zero-fraud-zones-and-rank-extrapolation',version='v6',file='submission.csv',sha256='4c0ac048ac30dbec8eda0b067c029e5561c028ab60e87e18c40acd8dbd51e871'),
 'monya8':dict(ref='monya1/s6e11-zero-fraud-zones-and-rank-extrapolation',version='v8',file='submission.csv',sha256='52f45e033231b8a02c90c4eaaa1b5393cab587415b7e1abd4eee02de8e7c7bd1'),
 'dennis52':dict(ref='dennis6886/s6e11-fraud-signal-rank-fusion-four-refinements',version='v52',file='submission.csv',sha256='5778007f7a64fa8510c2d782ae5d2b4302f8ff06ee202874541c654da3802619')}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp');temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)


def discover(root):
    # Public prediction bundle uses role-prefixed names; source notebook outputs use submission*.csv.
    result={};wanted={v['sha256']:k for k,v in ARTIFACTS.items()}
    for path in sorted(Path(root).rglob('*.csv')):
        if not (path.name.startswith('submission') or path.name.startswith('rank_input_')):continue
        # Avoid hashing huge train/OOF banks; reference CSVs are below 12MB.
        if path.stat().st_size>12_000_000:continue
        digest=sha(path)
        if digest in wanted:result.setdefault(wanted[digest],path)
    return result


def acquire(root,out,keys,download=False):
    found=discover(root);found.update(discover(out))
    for key in keys:
        if key in found:continue
        spec=ARTIFACTS[key]
        if not download:raise FileNotFoundError(f'Missing exact {key}: {spec}. Attach the supplied pinned-input ZIP as Dataset, or enable DOWNLOAD_PUBLIC_INPUTS.')
        # Downloads public files only, with no Kaggle token or test labels; no upstream code is executed.
        import requests
        owner,slug=spec['ref'].split('/');r=requests.get('https://www.kaggle.com/api/v1/kernels/output',
            params=dict(userName=owner,kernelSlug=slug,versionLabel=spec['version']),timeout=60)
        r.raise_for_status();items=r.json()['files'];item=next(v for v in items if v['fileName']==spec['file'])
        url=item['url']
        from urllib.parse import urlparse
        host=urlparse(url).hostname or ''
        if urlparse(url).scheme!='https' or not (host.endswith('.kaggleusercontent.com') or host.endswith('.googleusercontent.com') or host=='storage.googleapis.com'):
            raise ValueError('Unexpected artifact host from Kaggle')
        path=Path(out)/'pinned_inputs'/('rank_input_'+key+'.csv');path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.partial');response=requests.get(url,stream=True,timeout=180);response.raise_for_status()
        with tmp.open('wb') as f:
            for b in response.iter_content(2**20):f.write(b)
        assert sha(tmp)==spec['sha256'],f'{key} has changed; refusing filename/version fallback'
        os.replace(tmp,path);found[key]=path
    return {k:found[k] for k in keys}


def aligned(path,ids):
    # Default pandas parsing intentionally matches the references; round_trip parsing can break source ties.
    d=pd.read_csv(path)
    if list(d.columns)!=['id','is_fraud'] or not d.id.is_unique:raise ValueError(f'Invalid submission schema/IDs: {path}')
    if len(d)!=len(ids) or set(d.id)!=set(ids):raise ValueError(f'ID coverage mismatch: {path}')
    p=d.set_index('id').loc[ids,'is_fraud'].to_numpy(dtype=float)
    if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():raise ValueError(f'Invalid probabilities: {path}')
    return p


def competition(root,explicit=None):
    if explicit:return Path(explicit)
    candidates=[]
    for path in Path(root).rglob('train.csv'):
        cols=pd.read_csv(path,nrows=0).columns
        if len(cols)==26 and {'is_fraud','merchant_risk_score','velocity_score'}<=set(cols) and all((path.parent/n).is_file() for n in ['test.csv','sample_submission.csv']):candidates.append(path.parent)
    candidates=[p for p in candidates if not any(q in p.parents for q in candidates)]
    if len(candidates)!=1:raise ValueError(f'Set COMPETITION_ROOT. Complete candidates: {candidates}')
    return candidates[0]
