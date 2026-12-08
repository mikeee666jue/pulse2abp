import numpy as np, json, os
R='results/refcal'; L=np.load
subj_all=np.load('results/ids/test/meta.npz')['subj']
G=[1,3,6,15,30,60,120,240]
def ci(e,subj,B=1000):
    u,inv=np.unique(subj,return_inverse=True); s=np.bincount(inv,weights=e); n=np.bincount(inv).astype(float)
    ii=np.random.default_rng(0).integers(len(u),size=(B,len(u))); m=s[ii].sum(1)/n[ii].sum(1)
    return [float(e.mean()),float(np.percentile(m,2.5)),float(np.percentile(m,97.5))]
def err(p,q=2):
    z=L(p); return np.abs(z['samples'].mean(1)[:,q]-z['truth'][:,q]), subj_all[z['idx']]
out={'G':G,'stale':{}, 'stale_sbp':{}, 'noise':{}}
files={'hold':'p1_ppg/past_g{g}_hold','diff':'diff_b1/past_g{g}','num':'p1_num/past_g{g}','pair':'p1_ppg/past_g{g}','pair_seed1':'p1_ppg_seed1/past_g{g}','blind':'p1_ppg/past_g{g}_blind','robust':'p1_ppg_robust/past_g{g}'}
for k,f in files.items():
    out['stale'][k]=[ci(*err(f'{R}/'+f.format(g=g)+'.npz')) for g in G]
    out['stale_sbp'][k]=[ci(*err(f'{R}/'+f.format(g=g)+'.npz',0)) for g in G]
nf={'hold':'p1_ppg/past_g{g}_noise8_hold','diff':'diff_b1/past_g{g}_noise8','num':'p1_num/past_g{g}_noise8','pair':'p1_ppg/past_g{g}_noise8','robust':'p1_ppg_robust/past_g{g}_noise8','blind':'p1_ppg/past_g{g}_blind'}
for k,f in nf.items(): out['noise'][k]=[ci(*err(f'{R}/'+f.format(g=g)+'.npz')) for g in G]
out['n']=[int(len(L(f'{R}/p1_ppg/past_g{g}.npz')['idx'])) for g in G]
# generator by age
# Which generator runs the figures show: '_s45k' = the 45,000-step runs (2026-11-30), '' = the 15,000-step runs.
# The keys of out['gen'] stay 'p1_ppg_gen' and 'p1_ppg_gen_robust' whichever is chosen; out['gen_runs'] names the runs,
# and out['gen_15k'] keeps the 15,000-step numbers next to them.
SUF=os.environ.get('GEN_SUFFIX','_s45k')
GG=[1,6,30,60,240]; out['GG']=GG; out['gen']={}; out['gen_15k']={}; out['gen_runs']={}
def gen_numbers(run):
    r={m:[json.load(open(f'{R}/{run}/past_g{g}.json'))['metrics']['map'][m] for g in GG] for m in ('mae','crps','cov90','width90')}
    for name in ('fixed','other','far','past_g30_noise8','past_g30_numbers','past_g30_blind'):
        if os.path.exists(f'{R}/{run}/{name}.json'):      # the 45,000-step runs were evaluated on fixed and other only
            j=json.load(open(f'{R}/{run}/{name}.json'))['metrics']['map']; r[name]={m:j[m] for m in ('mae','crps','cov90','width90')}
    return r
for role in ('p1_ppg_gen','p1_ppg_gen_robust'):
    out['gen'][role]=gen_numbers(role+SUF); out['gen_15k'][role]=gen_numbers(role); out['gen_runs'][role]=role+SUF
out['reg_by_age']={run:[float(np.abs(L(f'{R}/{run}/past_g{g}.npz')['samples'].mean(1)[:,2]-L(f'{R}/{run}/past_g{g}.npz')['truth'][:,2]).mean()) for g in GG] for run in ('p1_ppg','p1_ppg_robust')}
# reliability of P(MAP<65), pooled over ages 6,30,60 and per age 30
def reliab(gs):
    P=[];Y=[]
    for g in gs:
        z=L(f'{R}/p1_ppg_gen{SUF}/past_g{g}.npz'); P.append((z['samples'][:,:,2]<65).mean(1)); Y.append(z['truth'][:,2]<65)
    P=np.concatenate(P);Y=np.concatenate(Y); edges=[0,0.025,0.15,0.3,0.45,0.6,0.75,0.9,0.975,1.0001]; r=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        m=(P>=lo)&(P<hi)
        if m.sum()>=30:
            p=float(Y[m].mean()); n=int(m.sum()); se=(p*(1-p)/n)**0.5
            r.append([float(P[m].mean()),p,n,se])
    return r
out['reliab_30']=reliab([30]); out['reliab_all']=reliab([6,30,60,240])
# re-cuff
def auroc(score,y):
    o=np.argsort(score,kind='mergesort'); s=score[o]; r=np.empty(len(s)); i=0
    while i<len(s):
        j=i
        while j+1<len(s) and s[j+1]==s[i]: j+=1
        r[i:j+1]=(i+j)/2+1; i=j+1
    rk=np.empty(len(s)); rk[o]=r; n1=y.sum(); n0=len(y)-n1
    return float((rk[y].sum()-n1*(n1+1)/2)/(n1*n0))
out['recuff']={}
for g in (6,30,60,240):
    reg=L(f'{R}/p1_ppg/past_g{g}.npz'); dif=L(f'{R}/diff_b1/past_g{g}.npz'); gen=L(f'{R}/p1_ppg_gen{SUF}/past_g{g}.npz'); num=L(f'{R}/p1_num/past_g{g}.npz')
    t=reg['truth'][:,2]; r=reg['cal'][:,2]; chg=np.abs(t-r); s=subj_all[reg['idx']]
    sc={'pair':np.abs(reg['samples'][:,0,2]-r),'diff':np.abs(dif['f_now'][:,2]-dif['f_ref'][:,2]),'num':np.abs(num['samples'][:,0,2]-r),'spread':gen['samples'][:,:,2].std(1,ddof=1)}
    e_reg=np.abs(reg['samples'][:,0,2]-t); n=len(t); rnd=np.random.default_rng(0).random(n)
    res={'auroc10':{k:auroc(v,chg>=10) for k,v in sc.items()},'auroc20':{k:auroc(v,chg>=20) for k,v in sc.items()},'frac':{}}
    for frac in (0.1,0.2,0.3,0.5):
        k=int(frac*n)
        def after(e,score):
            o=np.argsort(-score); e=e.copy(); e[o[:k]]=1.72; return e
        res['frac'][str(frac)]={'hold':{'none':ci(chg,s),'random':ci(after(chg,rnd),s),'model':ci(after(chg,sc['pair']),s),'diff':ci(after(chg,sc['diff']),s),'best':ci(after(chg,chg),s)},
                                'show_model':{'none':ci(e_reg,s),'random':ci(after(e_reg,rnd),s),'model':ci(after(e_reg,sc['pair']),s),'best':ci(after(e_reg,e_reg),s)}}
    out['recuff'][str(g)]=res
# hypotension since the reading
out['hypo']={}
for g in G:
    reg=L(f'{R}/p1_ppg/past_g{g}.npz'); t=reg['truth'][:,2]; r=reg['cal'][:,2]; y=t<65; new=r>=65
    f=lambda p: auroc(-L(p)['samples'].mean(1)[new,2], y[new])
    out['hypo'][str(g)]={'n_new':int((y&new).sum()),'hold':auroc(-r[new],y[new]),'diff':f(f'{R}/diff_b1/past_g{g}.npz'),'num':f(f'{R}/p1_num/past_g{g}.npz'),'pair':f(f'{R}/p1_ppg/past_g{g}.npz'),'blind':f(f'{R}/p1_ppg/past_g{g}_blind.npz')}
# ladder pieces
b0=json.load(open('results/b0.json')); out['b0_keys']=list(b0)[:12]
out['shape']={n:json.load(open(f'results/shape/{n}.json')) for n in ('b1_s15k','m1_s15k','g1_twin','g1','p1_ppg_g30','p1_ppg_gen_g30','m3_s15k','r1_ppg','r1_num')+tuple(n for n in ('p1_ppg_gen_s45k_g30','p1_ppg_gen_robust_s45k_g30') if os.path.exists(f'results/shape/{n}.json'))}
for n in out['shape']: out['shape'][n].pop('config',None)
os.makedirs('figures/poster',exist_ok=True)
json.dump(out,open('figures/poster/poster_data.json','w'))
print('ok', os.path.getsize('figures/poster/poster_data.json'))
print(json.dumps(b0)[:600])
