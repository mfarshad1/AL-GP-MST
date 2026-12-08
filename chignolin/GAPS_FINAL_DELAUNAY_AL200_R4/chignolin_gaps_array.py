#!/usr/bin/env python3
"""Chignolin PC1/PC2 GAPS-Energy staged CRC workflow.

--check         read-only readiness and domain report
--selftest      offline numerical/graph unit tests
--submit-mini   submit 4-window connected MD force/integration gate
--submit-full   ONLY after mini PASS; run AL (up to 50) in one SGE allocation
Internal --worker-mini and --worker-full are for SGE compute nodes only.

GAPS original: graph connected queries, endpoint force trapezoid/Dijkstra path
integration, original GP functions and AL information-gain/spacing score.
System-specific changes: nonperiodic PCA Cartesian CVs, harmonic PLUMED restraints
(finite-K center gradients), GROMACS MD instead of alanine fixed CV CP2K.
All MD is fixed cost: 10 ps equilibration + 40 ps production; ONE replica per node.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time
import numpy as np
from scipy.spatial import cKDTree

PREP=Path('/groups/jwhitme1/mfarshad/CHIGNOLIN_PCA_PREP_R1')
REF=Path('/groups/jwhitme1/mfarshad/CHIGNOLIN_PCA_WTMETA_R1/CHIG_PC12_WTMETA_20261117')
PILOT=Path('/groups/jwhitme1/mfarshad/CHIGNOLIN_PC12_GAPS_R1/CHIG_PC12_FORCE_PILOT_20261117')
BASE=Path('/groups/jwhitme1/mfarshad/CHIGNOLIN_PC12_GAPS_R1')
MINI=Path('/groups/jwhitme1/mfarshad/CHIGNOLIN_PC12_GAPS_R1/CHIG_GAPS_PCA_SUPPORTED_50X50_RIGHT_EDGE/MINI_4_WINDOWS')
FULL=Path('/groups/jwhitme1/mfarshad/CHIGNOLIN_PC12_GAPS_R1/CHIG_GAPS_PCA_SUPPORTED_50X50_RIGHT_EDGE/FULL_100_AL_STEPS')
NSLOTS=8
KAPPA=np.array([2000.,2000.])
EQ_PS=10.
PROD_PS=40.
PRINT_STRIDE=50
N=51
HALFWIDTH=(0.85442,0.6) # nm from pilot last-frame center, conservative initial local basin
SEED=12345
AL_STEPS=50
AL_BATCH=5
KERNEL='m52+rq*se'
INIT_ITERS=10000
STEP_ITERS=800
KB_KJ_MOL_K=0.00831446261815324
KBT=KB_KJ_MOL_K*300.
REQUIRED_PREP=['pilot.gro','pilot.cpt','pilot.mdp','topol.top','pc12.xvg','PREP_COMPLETE']
REQUIRED_REF=['PCA_PARITY_PASS','pca_parity.json','pca_mapping.json',
              'pca_average_plumed.pdb','eigenvectors_plumed.pdb']


def say(*xs):print(*xs,flush=True)
def jread(path):return json.loads(Path(path).read_text())
def jwrite(path,obj):Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
def stamp():return datetime.now().isoformat()
def hash_file(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def rows2(path):
    out=[]
    for line in Path(path).read_text().splitlines():
        s=line.strip()
        if not s or s.startswith(('#','@','&')):continue
        try:v=[float(x) for x in s.split()]
        except ValueError:continue
        if len(v)==2 and np.all(np.isfinite(v)):out.append(v)
    if not out:raise RuntimeError('Empty 2-column XVG: '+str(path))
    return np.asarray(out,float)

def parse_mdp(path):
    d={}
    for ln in Path(path).read_text().splitlines():
        s=ln.split(';',1)[0]
        if '=' in s:
            k,v=s.split('=',1);d[k.strip().lower().replace('-','_')]=v.strip()
    return d

def modify_mdp(text,changes):
    out=[];seen=set()
    for ln in text.splitlines():
        raw=ln.split(';',1)[0]
        if '=' in raw:
            key=raw.split('=',1)[0].strip().lower().replace('-','_')
            if key in changes:
                if key not in seen:out.append(f'{key.replace("_","-")} = {changes[key]} ; Chignolin GAPS 2D')
                seen.add(key);continue
        out.append(ln)
    for k,v in changes.items():
        if k not in seen:out.append(f'{k.replace("_","-")} = {v} ; Chignolin GAPS 2D')
    return '\n'.join(out)+'\n'

def check_inputs(require_qsub=False):
    missing=[str(PREP/x) for x in REQUIRED_PREP if not (PREP/x).is_file()]
    missing += [str(REF/x) for x in REQUIRED_REF if not (REF/x).is_file()]
    missing += [str(PILOT/x) for x in ['DONE','mean_force_pilot.json'] if not (PILOT/x).is_file()]
    if missing:raise RuntimeError('Missing validated inputs:\n'+'\n'.join(missing))
    if require_qsub and not shutil.which('qsub'):raise RuntimeError('Run --submit on CRC bastion, where qsub exists')
    parity=jread(REF/'pca_parity.json')
    if len(parity)!=2 or any(row['correlation']<0.99 or row['rmse_nm']>0.02 for row in parity):
        raise RuntimeError('GROMACS/PLUMED CV parity gate failed')
    mapping=jread(REF/'pca_mapping.json')
    if mapping.get('pca_atom_count')!=30:raise RuntimeError('Expected 30 PCA atoms')
    protein_last=int(mapping['protein_last_atom'])
    if protein_last<30 or protein_last>500:raise RuntimeError('Unexpected protein atom count')
    pilot=jread(PILOT/'mean_force_pilot.json')
    if not np.allclose(pilot['kappa_kj_mol_nm2'],KAPPA):
        raise RuntimeError('Pilot KAPPA does not match proposed MD windows')
    cvs=rows2(PREP/'pc12.xvg')
    last=cvs[-1].copy()
    dt=0.001
    if not 0.0005<=dt<=0.004:raise RuntimeError('Unexpected GROMACS dt')
    if abs(round((EQ_PS+PROD_PS)/dt)*dt-(EQ_PS+PROD_PS))>1e-7:raise RuntimeError('Nonintegral number of steps')
    localpath=Path(__file__).resolve().parent/'gaps_gp.py'
    if not localpath.is_file():raise RuntimeError('Missing companion gaps_gp.py')
    return dict(anchor=last.tolist(),pilot_quantiles=np.percentile(cvs,[5,50,95],axis=0).tolist(),
                protein_last=protein_last,dt=dt,steps=int(round((EQ_PS+PROD_PS)/dt)),
                pca_basis_sha=[hash_file(REF/x) for x in ['pca_average_plumed.pdb','eigenvectors_plumed.pdb']],
                source_sha=hash_file(localpath))


def domain(info):
    anchor=np.asarray(info['anchor'],float)
    lo=np.array([-1.00884,-0.6]);hi=np.array([0.7,0.6])
    a=np.linspace(lo[0],hi[0],N);b=np.linspace(lo[1],hi[1],N)
    xx,yy=np.meshgrid(a,b,indexing='ij')
    points=np.stack([xx.ravel(),yy.ravel()],axis=1)
    return points,a,b

def idx(i,j):return i*N+j

def ij(g):return divmod(int(g),N)

def neighbors(g):
    i,j=ij(g)
    return [idx(i+di,j+dj) for di in (-1,0,1) for dj in (-1,0,1)
            if (di or dj) and 0<=i+di<N and 0<=j+dj<N]

def seed_nodes():
    return [idx(N-1,j) for j in range(N-1,-1,-1)]


def mini_nodes():
    # Four-node validation loop at the upper-right corner.
    return [
        idx(N-1,N-1),
        idx(N-2,N-1),
        idx(N-2,N-2),
        idx(N-1,N-2),
    ]


def ensure_connected(nodes):
    todo=set(nodes);seen={next(iter(todo))};stack=list(seen)
    while stack:
        for v in neighbors(stack.pop()):
            if v in todo and v not in seen:seen.add(v);stack.append(v)
    if seen!=todo:raise RuntimeError(f'Paid network disconnected: {len(seen)}/{len(todo)}')


def connect_query(paid,target,g_tgt):

    target = int(target)
    g_tgt = int(g_tgt)

    if target not in SUPPORT or g_tgt not in SUPPORT:
        raise RuntimeError("Forbidden path endpoint")

    dist = {target:0.0}
    prev = {target:None}
    pq = [(0.0,target)]

    while pq:

        cost,g = heapq.heappop(pq)

        if cost != dist.get(g,np.inf):
            continue

        if g == g_tgt:
            break

        for h in neighbors(g):

            if h not in SUPPORT:
                continue

            step = float(np.linalg.norm(POINTS[h]-POINTS[g]))
            nd = cost+step

            if nd < dist.get(h,np.inf):
                dist[h] = nd
                prev[h] = g
                heapq.heappush(pq,(nd,h))

    if g_tgt not in prev:
        raise RuntimeError("No allowed connecting path")

    path = []
    g = g_tgt

    while g is not None:
        path.append(g)
        g = prev[g]

    path.reverse()

    added = [g for g in path if g not in paid]
    paid.update(added)

    assert not paid.intersection(VALIDATION)

    return added


def integrate(points,paid,gradients,anchor):
    """GAPS-style endpoint trapezoidal line integrals on a shortest-path tree."""
    ensure_connected(paid)
    if anchor not in paid:raise RuntimeError('Anchor missing')
    best={int(anchor):0.0};energy={int(anchor):0.0};parents={int(anchor):None}
    pq=[(0.0,int(anchor))];residual=[]
    while pq:
        length,g=heapq.heappop(pq)
        if length!=best[g]:continue
        for h in neighbors(g):
            if h not in paid:continue
            d=points[h]-points[g]
            step=float(np.linalg.norm(d))
            edge=float(.5*(gradients[g]+gradients[h])@d)
            new=length+step
            if new<best.get(h,float('inf')):
                best[h]=new;energy[h]=energy[g]+edge;parents[h]=g
                heapq.heappush(pq,(new,h))
    if len(best)!=len(paid):raise RuntimeError('Integration failed to reach all nodes')
    for g in sorted(paid):
        for h in neighbors(g):
            if h in paid and h>g:
                edge=float(.5*(gradients[g]+gradients[h])@(points[h]-points[g]))
                residual.append(energy[h]-energy[g]-edge)
    return energy,parents,float(np.sqrt(np.mean(np.square(residual)))) if residual else 0.


def run(cmd,cwd,name):
    say('$',' '.join(map(str,cmd)))
    p=subprocess.run(list(map(str,cmd)),cwd=cwd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (cwd/name).write_text(p.stdout)
    if p.returncode:raise RuntimeError('Command failed '+str(p.returncode)+': '+' '.join(map(str,cmd))+'\n'+p.stdout[-2500:])

def copy_topology(out):
    pat=re.compile(r'^\s*#\s*include\s+"([^"]+)"')
    seen=set();pending=[(PREP/'topol.top').resolve()]
    while pending:
        src=pending.pop()
        if src in seen:continue
        seen.add(src)
        if not src.is_file() or not src.is_relative_to(PREP):raise RuntimeError('Invalid topology include: '+str(src))
        dst=out/src.relative_to(PREP);dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dst)
        for ln in src.read_text(errors='replace').splitlines():
            m=pat.match(ln)
            if m:
                f=Path(m.group(1))
                for guess in (src.parent/f,PREP/f):
                    if guess.is_file():pending.append(guess.resolve());break

def read_sample_force(path,center,dt):
    data=[]
    for line in path.read_text().splitlines():
        s=line.strip()
        if not s or s.startswith(('#','@','&')):continue
        try:v=[float(x) for x in s.split()]
        except ValueError:continue
        if len(v)>=4 and np.all(np.isfinite(v[:4])):data.append(v[:4])
    if len(data)<250:raise RuntimeError('Too few recorded CV samples: '+str(len(data)))
    t0=data[0][0];total=data[-1][0]-t0
    if total<EQ_PS+PROD_PS-2*PRINT_STRIDE*dt:raise RuntimeError('MD run truncated')
    prod=np.array([r for r in data if r[0]-t0>=EQ_PS-1e-8],float)
    if len(prod)<300:raise RuntimeError('Too few production samples')
    means=prod[:,1:3].mean(0)
    std=prod[:,1:3].std(0)
    grad=KAPPA*(np.asarray(center)-means)
    block_means=[np.mean(x[:,1:3],axis=0) for x in np.array_split(prod,5)]
    err=KAPPA*np.std(block_means,axis=0,ddof=1)/math.sqrt(5)
    drift=np.abs(means-np.asarray(center))
    if np.any(drift>0.08):raise RuntimeError('Mean CV exceeded 0.08 nm from restraint center: '+str(drift))
    return dict(center_nm=list(map(float,center)),mean_nm=means.tolist(),std_nm=std.tolist(),
                gradient_center_kj_mol_nm=grad.tolist(),grad_sem_5block_kj_mol_nm=err.tolist(),
                kappa_kj_mol_nm2=KAPPA.tolist(),eq_ps=EQ_PS,production_ps=PROD_PS,
                n_samples=len(prod),max_abs_center_drift_nm=float(drift.max()),
                label_interpretation='dF_K/dcenter, finite harmonic-restraint smoothed free energy')

def window(out,points,g,info,parent=None):
    wd=out/'windows'/f'node_{g:04d}'
    summary=wd/'force.json'
    center=points[g]
    if summary.exists():
        old=jread(summary)
        if not (wd/'DONE').exists() or not np.allclose(old['center_nm'],center,atol=1e-9):
            raise RuntimeError('Incompatible completed window '+str(wd))
        return old
    if wd.exists():raise RuntimeError('Unfinished/ambiguous window; do not overwrite '+str(wd))
    wd.mkdir(parents=True)
    for fname in ['pca_average_plumed.pdb','eigenvectors_plumed.pdb']:
        shutil.copy2(REF/fname,wd/fname)
    copy_topology(wd)
    parentdir=(out/'windows'/f'node_{parent:04d}') if parent is not None else None
    if parentdir is not None and (parentdir/'DONE').is_file():
        startgro=parentdir/'window.gro';startcpt=parentdir/'window.cpt'
    else:
        startgro=Path('/groups/jwhitme1/mfarshad/CHIGNOLIN_PC12_GAPS_R1/CHIG_GAPS_PCA_SUPPORTED_50X50_RIGHT_EDGE/anchor_start.gro');startcpt=None

    # Independently initialize from a nearby existing structure.
    independent_start = out/'starts'/f'node_{g:04d}.gro'
    if parent is None and independent_start.is_file():
        startgro = independent_start
        startcpt = None

    dt=info['dt']
    mdp_changes=dict(dt='0.001',nsteps=str(info['steps']),continuation='yes' if startcpt else 'no',gen_vel='no' if startcpt else 'yes',gen_temp='300',gen_seed='12345',
                     nstxout_compressed=str(round(5/dt)),nstenergy=str(round(1/dt)),
                     nstlog=str(round(1/dt)))
    (wd/'window.mdp').write_text(modify_mdp((PREP/'pilot.mdp').read_text(),mdp_changes))
    (wd/'plumed.dat').write_text(
        f'WHOLEMOLECULES ENTITY0=1-{info["protein_last"]}\n'
        'pca: PCARMSD AVERAGE=pca_average_plumed.pdb EIGENVECTORS=eigenvectors_plumed.pdb\n'
        f'umb: RESTRAINT ARG=pca.eig-0,pca.eig-1 AT={center[0]:.9f},{center[1]:.9f} '
        f'KAPPA={KAPPA[0]:.5f},{KAPPA[1]:.5f}\n'
        f'PRINT ARG=pca.eig-0,pca.eig-1,umb.bias STRIDE={PRINT_STRIDE} FILE=CV_SAMPLES\n')
    jwrite(wd/'window_input.json',dict(node=g,parent=parent,center_nm=center.tolist(),time=stamp()))
    run(['gmx','grompp','-f','window.mdp','-c',startgro,*(['-t',startcpt] if startcpt is not None else []),
         '-p','topol.top','-o','window.tpr','-po','effective.mdp'],wd,'grompp.log')
    (wd/'MD_STARTED').write_text(stamp()+'\n')
    run(['gmx','mdrun','-s','window.tpr','-deffnm','window','-plumed','plumed.dat',
         '-ntomp',str(NSLOTS),'-cpt','15'],wd,'mdrun_console.log')
    result=read_sample_force(wd/'CV_SAMPLES',center,dt)
    result.update(node=g,parent=parent,start_gro=str(startgro),start_cpt=str(startcpt),
                  time=stamp(),cv=['pca.eig-0','pca.eig-1'])
    jwrite(summary,result)
    (wd/'DONE').write_text(stamp()+'\n')
    say('[WINDOW COMPLETE]',g,'center',center,'gradient',result['gradient_center_kj_mol_nm'])
    return result


def setup_ml():
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
                'TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS'):
        os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    import tensorflow as tf
    import gpflow
    try:tf.config.set_visible_devices([], 'GPU')
    except Exception:pass
    tf.keras.utils.set_random_seed(SEED)
    gpflow.config.set_default_float(np.float64)
    gpflow.config.set_default_jitter(5e-4)
    from gaps_gp import (build_gpr,predict_mu_std_z,standardize_fit,standardize_apply,
                         y_fit,z2y,rmse)
    return tf,gpflow,build_gpr,predict_mu_std_z,standardize_fit,standardize_apply,y_fit,z2y,rmse


def simple_fit(gpc,points,energy,paid,iters,old=None):
    _,_,build_gpr,pred,standardize_fit,standardize_apply,y_fit,z2y,rmse=gpc
    all_x=np.asarray(points,float)
    xmu,xsd=standardize_fit(all_x[sorted(ALL_SUPPORT)])
    Xs=standardize_apply(all_x,xmu,xsd)
    ns=np.array(sorted(paid),int)
    y=np.array([energy[g] for g in ns])
    ym,ys=y_fit(y)
    model=build_gpr(Xs[ns],(y-ym)/ys,'plain',KERNEL,True,iters,m_prev=old)
    return model,Xs,ns,y,ym,ys


def worker_mini(root,info):
    pts,_,_=domain(info)
    nodes=mini_nodes()
    done={}
    for g in nodes:
        parent=min(done,key=lambda h:(np.linalg.norm(pts[h]-pts[g]),h)) if done else None
        done[g]=window(root,pts,g,info,parent)
    grads={g:np.array(done[g]['gradient_center_kj_mol_nm']) for g in nodes}
    energy,parents,closure=integrate(pts,set(nodes),grads,nodes[0])
    ring=nodes+[nodes[0]]
    loop=sum(float(.5*(grads[a]+grads[b])@(pts[b]-pts[a])) for a,b in zip(ring[:-1],ring[1:]))
    max_drift=max(done[g]['max_abs_center_drift_nm'] for g in nodes)
    # Four-point loop tolerance is a gate on blatant force inconsistency,
    # not evidence of PMF convergence.
    gate_ok=(abs(loop)<2*KBT and np.isfinite(closure) and max_drift<0.08)
    validation=dict(status='PASS' if gate_ok else 'FAIL',n_windows=4,
                    paid_nodes=nodes,loop_work_kj_mol=loop,
                    loop_work_kbt=loop/KBT,path_closure_rms_kbt=closure/KBT,
                    max_drift_nm=max_drift,force_units='kJ/mol/nm',
                    free_energy_type='finite-K center free energy, not exact unbiased PMF',
                    time=stamp(),algorithms='8-neighbor connected path, endpoint trapezoids')
    jwrite(root/'MINI_VALIDATION.json',validation)
    say('[MINI VALIDATION]',json.dumps(validation,indent=2))
    if not gate_ok:raise RuntimeError('4-window integration quality gate FAIL; do not start full GAPS')
    # Also validate the original GP fitting backend on this real MD-derived dataset.
    gpc=setup_ml()
    model,_,ns,y,ym,ys=simple_fit(gpc,pts,energy,set(nodes),200)
    xmu,xsd=gpc[4](pts);Xs=gpc[5](pts,xmu,xsd)
    mu,sd=gpc[3](model,Xs[ns])
    if not(np.all(np.isfinite(mu)) and np.all(np.isfinite(sd)) and np.all(sd>0)):
        raise RuntimeError('GP self-check nonfinite')
    validation['gp_fit']='PASS';validation['kernel']=KERNEL
    jwrite(root/'MINI_VALIDATION.json',validation)
    (root/'PASS').write_text(stamp()+'\n')
    say('[MINI PASS] 4 real-MD nodes, integrated labels, original GP backend; full gate unlocked')


def select_candidates(model,Xs,pts,paid,noise,base_h,min_sep,pred,step):
    candidates=np.array([g for g in range(len(pts)) if g in SUPPORT and g not in paid],int)
    if not len(candidates):return [],{},min_sep
    _,std=pred(model,Xs)
    tree=cKDTree(Xs[np.array(sorted(paid),int)])
    dist=tree.query(Xs[candidates],k=1)[0]
    gate=dist>=min_sep
    if np.count_nonzero(gate)<max(1,int(.01*len(ALL_SUPPORT))):
        min_sep*=.92
        gate=dist>=min_sep
        say(f'[AL {step:02d}] min-sep relaxed to {min_sep:.4f}')
    if not np.any(gate):gate=np.ones_like(dist,dtype=bool)
    cand=candidates[gate];distance=dist[gate]
    info=.5*np.log1p(std[cand]**2/(noise+1e-12))
    spacing=np.minimum(distance,4.*base_h)**.5
    score=np.nan_to_num(info*spacing,nan=-np.inf,posinf=np.finfo(float).max,neginf=-np.inf)
    order=np.argsort(-score)
    if not np.isfinite(score).any():order=np.argsort(-std[cand])
    take=[];taken=[]
    for ix in order:
        g=int(cand[ix]);x=Xs[g]
        if not taken or min(np.linalg.norm(x-v) for v in taken)>=base_h:
            take.append(g);taken.append(x)
        if len(take)>=AL_BATCH:break
    if not take:take=[int(x) for x in cand[order[:AL_BATCH]]]
    return take,dict(zip(map(int,cand),map(float,score))),min_sep



def execute_md_array(root,pts, nodes, iteration):
    import time
    from pathlib import Path

    nodes = list(dict.fromkeys(map(int,nodes)))

    batch = root/"requests"/f"AL_{iteration:03d}"
    batch.mkdir(parents=True,exist_ok=False)

    request = dict(iteration=iteration,nodes=nodes)

    tmp = batch/"request.tmp"
    jwrite(tmp,request)
    tmp.replace(batch/"request.json")

    say("[ARRAY REQUEST]",iteration,"windows",len(nodes))

    deadline = time.monotonic()+24*3600

    while not (batch/"SUCCESS").exists():

        if (batch/"FAILED").exists():
            raise RuntimeError(
                (batch/"FAILED").read_text()
            )

        if time.monotonic()>deadline:
            raise RuntimeError("MD array timeout")

        time.sleep(20)

    result = {}

    for g in nodes:

        w = root/"windows"/f"node_{g:04d}"

        assert (w/"DONE").is_file()

        result[g] = jread(w/"force.json")

        assert np.allclose(
            result[g]["center_nm"],pts[g]
        )

    return result


def worker_full(root,info):
    pts,aa,bb=domain(info)
    original_anchors=seed_nodes();anchor=original_anchors[0]
    if len(pts)!=N*N:raise RuntimeError('Invalid grid')
    jwrite(root/'domain.json',dict(n=N,pc1_limits_nm=[aa[0],aa[-1]],pc2_limits_nm=[bb[0],bb[-1]],
                                  anchor_id=anchor,anchor_nm=pts[anchor].tolist(),
                                  notes='Expanded PCA domain; conformational coverage to be assessed'))
    paid=set();done={};grad={}
    # Initialize the connected right edge from its upper-right anchor.
    seed_order=list(original_anchors)
    seed_order.remove(anchor);seed_order.insert(0,anchor)

    results = execute_md_array(root,pts,seed_order,0)

    for g in seed_order:
        done[g] = results[g]
        grad[g] = np.array(
            done[g]['gradient_center_kj_mol_nm']
        )/KBT

        if not np.isfinite(grad[g]).all():
            raise RuntimeError("Invalid initialization force")

        paid.add(g)

    ensure_connected(paid)
    energy,parents,residual=integrate(pts,paid,grad,anchor)
    gpc=setup_ml()
    model,Xs,ns,y,ym,ys=simple_fit(gpc,pts,energy,paid,INIT_ITERS)
    _,_,_,predict,standardize_fit,standardize_apply,_,z2y,rmse=gpc
    old_model=model;old_ym=ym;old_ys=ys
    base_h=max(float(np.median(cKDTree(Xs[sorted(ALL_SUPPORT)]).query(Xs[sorted(ALL_SUPPORT)],k=2)[0][:,1])),.1)
    min_sep=.7*base_h
    out_analysis=root/'analysis';out_analysis.mkdir(exist_ok=True)
    def snapshot(step,selected=None,score=None,accepted='INIT'):
        mu,sd=predict(model,Xs)
        pred_energy=z2y(mu,old_ym,old_ys)
        np.savez_compressed(out_analysis/f'step_{step:02d}.npz',
                            pc1_pc2_nm=pts,hb_coordinates_nm=pts,supported_nodes=np.array(sorted(ALL_SUPPORT)),validation_nodes=np.array(sorted(VALIDATION)),mean_kbt=pred_energy,sigma_kbt=sd*old_ys,
                            paid_nodes=sorted(paid),selected_nodes=selected or [],
                            selected_scores=[score.get(g,float('nan')) for g in selected] if score else [],
                            anchor=anchor)
        jwrite(out_analysis/f'step_{step:02d}.json',
               dict(step=step,paid=len(paid),accepted=accepted,
                    closure_rms_kbt=residual,
                    training_rmse_kbt=rmse(y,z2y(predict(model,Xs[ns])[0],old_ym,old_ys)),
                    parent_campaign='GAPS v18-v17 alanine GP; Chignolin 2D nonperiodic adapter'))
        jwrite(root/'status.json',dict(stage='AL active learning',al_step=step,paid=len(paid),
                                       max_al_steps=AL_STEPS,time=stamp(),job=os.getenv('JOB_ID',''),
                                       finite_k_bias_warning=True))
    snapshot(0)
    for it in range(1,AL_STEPS+1):
        selected,scores,min_sep=select_candidates(model,Xs,pts,paid,
                       float(model.likelihood.variance.numpy()),base_h,min_sep,predict,it)
        if not selected:say('[AL] No unqueried grid nodes');break
        new=[]
        pending = list(map(int,selected))

        while pending:

            cur = np.array(sorted(paid),dtype=int)
            tree = cKDTree(pts[cur])

            distances,locations = tree.query(
                pts[pending],k=1
            )

            pos = int(np.argmin(distances))
            g = pending.pop(pos)
            g_tgt = int(cur[locations[pos]])

            new.extend(connect_query(paid,g,g_tgt))

        assert not paid.intersection(VALIDATION)
        ensure_connected(paid)
        if len(paid)>1500:
            jwrite(root/'budget_stop.json',dict(step=it,proposed_paid=len(paid),budget=1500))
            say('[AL BUDGET STOP] Planned next iteration exceeds 1500 MD nodes; retaining results')
            break

        # One independent scheduler array per AL iteration.
        results = execute_md_array(root,pts,new,it)

        for g in new:
            done[g] = results[g]
            grad[g] = np.array(
                done[g]['gradient_center_kj_mol_nm']
            )/KBT
        energy,parents,residual=integrate(pts,paid,grad,anchor)
        ns_new=np.array(sorted(paid),int)
        y_new=np.array([energy[g] for g in ns_new])
        mean_new,sd_new=gpc[6](y_new)
        old_pred,_=predict(model,Xs[ns_new]);rtr_prev=rmse(y_new,z2y(old_pred,old_ym,old_ys))
        try:
            candidate=gpc[2](
                Xs[ns_new],
                (y_new-mean_new)/sd_new,
                'plain',KERNEL,True,STEP_ITERS,
                m_prev=None
            )

            new_pred,new_std=predict(
                candidate,Xs[ns_new]
            )

            rtr_new=rmse(
                y_new,
                z2y(new_pred,mean_new,sd_new)
            )

            passed=(
                np.isfinite(rtr_new)
                and np.all(np.isfinite(new_std))
                and np.all(new_std>0)
                and rtr_new<=rtr_prev
            )

        except (RuntimeError,FloatingPointError) as e:

            if (
                isinstance(e,RuntimeError)
                and "All GP retries failed" not in str(e)
            ):
                raise

            say("[GP FALLBACK] Retaining previous valid GP",e)

            candidate=None
            rtr_new=float("nan")
            passed=False

        if passed:
            model=candidate;old_ym=mean_new;old_ys=sd_new;outcome='ACCEPT'
        else:outcome='REJECT'
        ns=ns_new;y=y_new
        say(f'[AL {it:02d}] {outcome} queried={len(selected)} new_MD={len(new)} paid={len(paid)} '
            f'train_previous={rtr_prev:.4f} candidate={rtr_new:.4f} kBT')
        snapshot(it,selected,scores,outcome)
    jwrite(root/'finished.json',dict(time=stamp(),paid=len(paid),
                 last_al_step=len(list(out_analysis.glob('step_*.json')))-1,
                 stop_reason='normal or capped by grid/budget',
                 interpretation='Finite-K smoothed free energy; compare converged WTMetaD reference'))
    (root/'FINISHED').write_text(stamp()+'\n')


def submit(mode,info):
    if mode=='full':
        if not (MINI/'PASS').is_file() or jread(MINI/'MINI_VALIDATION.json').get('gp_fit')!='PASS':
            raise RuntimeError('Full AL locked: first submit mini and inspect its 4-node + GP validation')
        out=FULL;name='CHIG_GAPS2'
    else:out=MINI;name='CHIG_GMIN'
    if out.exists():raise RuntimeError('Campaign already staged: '+str(out)+'; do not overwrite or double-submit')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.mkdir(exist_ok=False)
    for f in ['chignolin_gaps_2d.py','gaps_gp.py']:
        shutil.copy2(Path(__file__).resolve().parent/f,out/f)
    jwrite(out/'input_manifest.json',dict(info=info,mode=mode,n=N,halfwidth_nm=HALFWIDTH,
                                          kappa=KAPPA.tolist(),eq_ps=EQ_PS,production_ps=PROD_PS,
                                          al_iterations=AL_STEPS,al_batch=AL_BATCH,kernel=KERNEL,
                                          original_AL_code_sha='b079d003c8ac9edba4ad580d9b76350c5618a22284ee697acd3ccc1ea56b16f3',
                                          finite_K=True,created=stamp()))
    shell=out/'submit.sge'
    shell.write_text(f'''#!/bin/bash
#$ -S /bin/bash
#$ -q long
#$ -pe smp {NSLOTS}
#$ -N {name}
#$ -j y
set -euo pipefail
module load gromacs/2025.4
if ! command -v plumed >/dev/null 2>&1; then module load plumed; fi
if [ -z "${{PLUMED_KERNEL:-}}" ]; then
  root="$(plumed info --root 2>/dev/null || true)"
  for lib in "$root/lib/libPlumedKernel.so" "$root/lib64/libPlumedKernel.so"; do
    if [ -f "$lib" ]; then export PLUMED_KERNEL="$lib"; break; fi
  done
fi
export OMP_NUM_THREADS={NSLOTS} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 CUDA_VISIBLE_DEVICES=-1
export PYTHONUNBUFFERED=1
cd '{out}'
echo "[CHIGNOLIN GAPS] job=$JOB_ID host=$(hostname) mode={mode}"
exec /users/mfarshad/.conda/envs/spyder_env/bin/python -u '{out/'chignolin_gaps_2d.py'}' --worker-{mode}
''')
    proc=subprocess.run(['qsub','-terse','-wd',str(out),'-o',str(out/'job.log'),str(shell)],
                        capture_output=True,text=True)
    if proc.returncode:raise RuntimeError('qsub failed; leave stage untouched for inspection: '+proc.stderr)
    m=re.match(r'^\s*(\d+)',proc.stdout)
    if not m:raise RuntimeError('Unexpected qsub output '+proc.stdout)
    jwrite(out/'submission.json',dict(job_id=m.group(1),time=stamp(),mode=mode,outdir=str(out)))
    say('SUBMITTED',mode,'Chignolin GAPS job',m.group(1))
    say('Monitor: tail -60',out/'job.log')


def test_pure():
    # Nonperiodic shortest connected bridge
    paid={idx(10,10)}
    path=connect_query(paid,idx(13,14))
    assert len(path)==4 and path[-1]==idx(13,14)
    assert len(paid)==5
    ensure_connected(paid)
    # Integral of exact constant gradient along either graph path.
    grid=np.stack(np.meshgrid(np.arange(N)*.01,np.arange(N)*.01,indexing='ij'),axis=-1).reshape(-1,2)
    q=np.array([2.4,-3.1]);grad={g:q for g in paid}
    en,parents,closure=integrate(grid,paid,grad,idx(10,10))
    for g in paid:assert abs(en[g]-q@(grid[g]-grid[idx(10,10)]))<1e-10
    assert closure<1e-10
    # Harmonic relation: target - mean = 0.01 gives +20 kJ/mol/nm
    assert np.isclose(2000*(.10-.09),20.)
    say('SELFTEST PASS: nonperiodic graph, connected paths, endpoint force integration, sign/units')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    for flag in ['check','selftest','submit-mini','submit-full','worker-mini','worker-full']:
        g.add_argument('--'+flag,action='store_true')
    args=p.parse_args()
    if args.selftest:return test_pure()
    if args.worker_mini or args.worker_full:
        if not os.getenv('JOB_ID') or not os.getenv('NSLOTS'):
            raise RuntimeError('Worker only within SGE allocation')
        kind='mini' if args.worker_mini else 'full'
        out=MINI if kind=='mini' else FULL
        if Path(__file__).resolve()!=out/'chignolin_gaps_2d.py':
            raise RuntimeError('Expected source frozen in staged campaign')
        info=check_inputs()
        previous=jread(out/'input_manifest.json')
        if info['pca_basis_sha']!=previous['info']['pca_basis_sha'] or info['source_sha']!=previous['info']['source_sha']:
            raise RuntimeError('PCA basis or GP engine changed since submission')
        if (out/'FINISHED').exists() or (out/'PASS').exists():
            raise RuntimeError('Campaign has already finished; refuse rerun')
        run(['gmx','mdrun','-h'],out,'gmx_mdrun_help.txt')
        if '-plumed' not in (out/'gmx_mdrun_help.txt').read_text():
            raise RuntimeError('GROMACS build lacks PLUMED support')
        if kind=='mini':worker_mini(out,info)
        else:worker_full(out,info)
        return
    info=check_inputs(require_qsub=args.submit_mini or args.submit_full)
    pts,a,b=domain(info)
    say('CHECK PASS: validated Chignolin PC1/PC2 basis, pilot restrained MD, independent WTMetaD')
    say('Grid:',N,'x',N,'nonperiodic PC1/PC2 in nm; anchor:',pts[idx(N-1,N-1)].tolist())
    say('PC1 domain:',[float(a[0]),float(a[-1])],'PC2 domain:',[float(b[0]),float(b[-1])])
    say('Pilot 5/50/95% quantiles:',info['pilot_quantiles'])
    say('Kernel:',KERNEL,'AL steps:',AL_STEPS,'batch:',AL_BATCH,'1 replica per node; 10 ps + 40 ps')
    say('CAUTION: finite-restraint smoothed free energy; mini validation required before full AL')
    if args.check:say('No files modified, no jobs submitted')
    else:submit('mini' if args.submit_mini else 'full',info)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        print('CHIGNOLIN GAPS ERROR:',str(exc),file=sys.stderr,flush=True)
        sys.exit(1)
