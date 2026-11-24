"""Holdout de 30 instancias (semente diferente), regra beta=1 congelada.
Executar: python validacao_independente_markov.py
Requer data/cenario_misto_climatizacao_2025.csv.
"""
from pathlib import Path
import numpy as np, pandas as pd
from comparar_operadores_swap_markov import instance,kernel,expected_time
ROOT=Path(__file__).resolve().parent.parent
SEED_HOLDOUT=20261201

def sample_holdout(df,n,rep):
    rng=np.random.default_rng(SEED_HOLDOUT+1000*n+rep)
    idx=np.sort(rng.choice(len(df),n,replace=False))
    sub=df.iloc[idx].copy().reset_index(drop=True)
    budget=int(round(sub.custo_misto_estimado.sum()*.40/1000))*1000
    return sub,budget

def main():
    df=pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    rows=[]
    for n in (8,10,12):
        for rep in range(10):
            sub,b=sample_holdout(df,n,rep)
            _,k,states,target,start=instance(sub,b)
            one=kernel(states,n,k,1);two=kernel(states,n,k,2)
            m=sub.matriculas.to_numpy(int)
            value={s:sum(int(m[i]) for i in range(n) if (s>>i)&1) for s in states}
            adapt={}
            for s in states:
                improves=any(t!=s and value[t]>value[s] and p>0 for t,p in one[s].items())
                adapt[s]=one[s] if improves else two[s]
            t1=expected_time(states,target,start,one)
            ta=expected_time(states,target,start,adapt)
            gain=(t1-ta)/t1*100 if t1>0 and np.isfinite(t1) and np.isfinite(ta) else (0. if t1==ta==0 else np.nan)
            # Count local traps for holdout hypothesis
            traps=sum(s not in target and not any(t!=s and value[t]>value[s] and p>0 for t,p in one[s].items()) for s in states)
            rows.append(dict(n=n,rep=rep+1,seed=SEED_HOLDOUT+1000*n+rep,budget=b,k=k,states_k=len(states),initial_optimal=start in target,local_traps=traps,t_1swap=t1,t_adapt=ta,gain_pct=gain,delta=t1-ta,instance_codes=';'.join(sub.codigo_escola)))
            print(f'{n}/{rep+1} states={len(states)} traps={traps} t1={t1:.3f} tA={ta:.3f} gain={gain:.3f}%',flush=True)
    out=pd.DataFrame(rows)
    out.to_csv(ROOT/'results'/'validacao_independente_30_instancias.csv',index=False)
    grouped=[]
    for n,g in out.groupby('n'):
        grouped.append(dict(n=n,instances=len(g),improved=int((g.delta>1e-7).sum()),worsened=int((g.delta<-1e-7).sum()),tied=int((abs(g.delta)<=1e-7).sum()),infinite=int((~np.isfinite(g.t_adapt)).sum()),trapped_instances=int((g.local_traps>0).sum()),median_t1=float(g.t_1swap.median()),median_t_adapt=float(g.t_adapt.median()),mean_gain_pct=float(g.gain_pct.mean()),max_gain_pct=float(g.gain_pct.max()),min_gain_pct=float(g.gain_pct.min())))
    summary=pd.DataFrame(grouped)
    summary.to_csv(ROOT/'results'/'resumo_validacao_independente.csv',index=False)
    print('\nSUMMARY\n',summary.to_string(index=False),flush=True)
    print('\nALL: improved',int((out.delta>1e-7).sum()),'worsened',int((out.delta<-1e-7).sum()),'ties',int((abs(out.delta)<=1e-7).sum()),'mean_gain',out.gain_pct.mean(),flush=True)
if __name__=='__main__':main()
