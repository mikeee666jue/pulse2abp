import numpy as np, json, os, glob
out={}
m=lambda p: {q: json.load(open(p))['metrics'][q]['mae'] for q in ('sbp','dbp','map')}
N='results/n7200_k19_s50'
out['ceiling']={k:m(f'{N}/{k}.json') for k in ('b1_s15k','m1_s15k','m1_s15k_seed1','m1_linear_s15k','m1_linear_s15k_seed1','m2_lora_s15k','m2_lora_s15k_seed1','m2_frozen_s15k','m2_full_s15k','m2_scratch_s15k')}
G='results/general'
for k,f in (('g1','g1/abp_from_ppg'),('g1_seed1','g1_seed1/abp_from_ppg'),('g1_ecg','g1/abp_from_ppg+ecg'),('g1_ecg_only','g1/abp_from_ecg'),('g1_twin','g1_twin/abp_from_ppg'),('g1_twin_ecg','g1_twin/abp_from_ppg+ecg')):
    if os.path.exists(f'{G}/{f}.json'): out['ceiling'][k]=m(f'{G}/{f}.json')
print(os.listdir(f'{G}/base')[:10] if os.path.exists(f'{G}/base') else 'no base')
b0=json.load(open('results/b0.json')); out['constant_20k']={q:b0['climatology'][q]['mae'] for q in ('sbp','dbp','map')}
# constant predictor on the 7200 segments: the best constant is unknown at test time; use the mean of the 20k climatology file only as a label
z=np.load(f'{N}/b1_s15k.npz'); t=z['truth']
out['n7200_truth_sd']={q:float(t[:,i].std()) for i,q in enumerate(('sbp','dbp','map'))}
ra=json.load(open('results/reanalysis_map.json')); out['reanalysis_keys']=list(ra)[:20]
print(json.dumps(ra)[:1500])
# gaps
gp={}
for g in ('0.25','1','2','4','8'):
    for who in ('g1','g1_twin'):
        for kind in ('alone','others'):
            f=f'{G}/{who}/abp_gap{g}_{kind}.json'
            if os.path.exists(f):
                j=json.load(open(f)); gp[f'{who}_{g}_{kind}']={k:(v if not isinstance(v,dict) else {kk:vv for kk,vv in list(v.items())[:8]}) for k,v in j.items() if k not in ('config','train_args')}
out['gaps_example']=gp.get('g1_1_others'); 
print(json.dumps(gp.get('g1_1_others'))[:900])
# AAMI
R='results/refcal_aami'; rows={'no_reading':'r1_ppg/none','hold':'r1_ppg/fixed_hold','diff':'diff_b1/fixed','num':'r1_num/fixed','pair':'r1_ppg/fixed','pair3':'r3_ppg/fixed'}
A={}
for k,p in rows.items():
    z=np.load(f'{R}/{p}.npz'); d=z['samples'].mean(1)-z['truth']
    A[k]={'mae':[float(np.abs(d[:,i]).mean()) for i in range(3)],'me':[float(d[:,i].mean()) for i in range(3)],'sd':[float(d[:,i].std()) for i in range(3)]}
out['aami']=A; out['aami_n']=int(len(z['idx']))
A5={}
for k,p in (('hold','p1_ppg/past_g30_hold'),('num','p1_num/past_g30'),('pair','p1_ppg/past_g30'),('no_reading','p1_ppg/past_g30_blind')):
    z=np.load(f'{R}/{p}.npz'); d=z['samples'].mean(1)-z['truth']; A5[k]=[float(np.abs(d[:,i]).mean()) for i in range(3)]
out['aami_5min']=A5; out['aami_5min_n']=int(len(z['idx']))
json.dump(out,open('figures/poster/poster_data2.json','w'))
print(json.dumps(out['ceiling'])); print(out['constant_20k'], out['aami_5min'], out['aami_5min_n'])
