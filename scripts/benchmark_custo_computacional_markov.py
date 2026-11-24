"""Benchmark exploratório reproduzível. Não modifica PostgreSQL.
Mede tempo de CPU de propostas 1/2-swap e de decisão adaptativa por enumeração
sem cache e com cache. Não é tempo esperado de primeira chegada.
Uso: python benchmark_custo_computacional_markov.py
"""
from pathlib import Path
import itertools, math, time, platform, sys
import numpy as np
import pandas as pd
from comparar_30_instancias_markov import sample_instance
from comparar_operadores_swap_markov import instance
ROOT=Path(__file__).resolve().parent.parent
SEED=20261107
STEPS=1600
REPS=3

def items(s,n):
    return [i for i in range(n) if s>>i&1], [i for i in range(n) if not(s>>i&1)]

def trial(s,n,costs,budget,rng,j):
    yes,no=items(s,n)
    if min(len(yes),len(no))<j: return s
    r=rng.choice(yes,size=j,replace=False)
    a=rng.choice(no,size=j,replace=False)
    new=s
    for i in r: new^=1<<int(i)
    for i in a: new^=1<<int(i)
    # Full cost for consistency with alternative algorithms
    spent=sum(int(costs[i]) for i in range(n) if new>>i&1)
    return new if spent<=budget else s

def assess(s,n,costs,mats,budget):
    yes,no=items(s,n)
    cost=sum(int(costs[i]) for i in yes)
    value=sum(int(mats[i]) for i in yes)
    p1=len(yes)*len(no)
    p2=math.comb(len(yes),2)*math.comb(len(no),2)
    v1=0;v2=0;improve1=False
    for i in yes:
        for j in no:
            if cost-int(costs[i])+int(costs[j])<=budget:
                v1+=1
                if value-int(mats[i])+int(mats[j])>value: improve1=True
    for ii in itertools.combinations(yes,2):
        ci=int(costs[ii[0]])+int(costs[ii[1]])
        for jj in itertools.combinations(no,2):
            if cost-ci+int(costs[jj[0]])+int(costs[jj[1]])<=budget:
                v2+=1
    R=(v2/p2)/(v1/p1) if v1 and p1 and p2 else 0.0
    return (not improve1) and v2>0 and R>=.20, R

def run_path(start,n,costs,mats,budget,mode,seed,steps):
    rng=np.random.default_rng(seed)
    s=start
    cache={}
    rejected=0; decisions=0
    t0=time.process_time_ns()
    for _ in range(steps):
        if mode=='1swap': j=1
        elif mode=='2swap': j=2
        elif mode=='adapt_sem_cache':
            dec,_=assess(s,n,costs,mats,budget)
            j=2 if dec else 1;decisions+=1
        else:
            if s not in cache: cache[s]=assess(s,n,costs,mats,budget)[0]
            j=2 if cache[s] else 1; decisions+=1
        old=s
        # 50% holding as in prior Markov models
        if rng.random()>=.5: s=trial(s,n,costs,budget,rng,j)
        if s==old: rejected+=1
    elapsed=(time.process_time_ns()-t0)/1e6
    return elapsed, rejected, len(cache)

def main():
    df=pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    rows=[]
    for n in (8,10,12):
      for rep in range(10):
        sub,b=sample_instance(df,n,rep)
        _,k,states,target,start=instance(sub,b)
        costs=sub.custo_misto_estimado.to_numpy(int)
        mats=sub.matriculas.to_numpy(int)
        for mode in ('1swap','2swap','adapt_sem_cache','adapt_com_cache'):
          for trial_id in range(REPS):
            ms,holding,cache=run_path(start,n,costs,mats,b,mode,SEED+rep*11+trial_id+1000*n,STEPS)
            rows.append(dict(n=n,caso=rep+1,rep=trial_id+1,algoritmo=mode,passos=STEPS,cpu_ms=ms,cpu_us_por_tentativa=1000*ms/STEPS,esperas_e_rejeicoes=holding,estados_diagnosticados=cache))
      print('Concluído tamanho',n,flush=True)
    out=pd.DataFrame(rows)
    out.to_csv(ROOT/'results'/'benchmark_custo_computacional_markov.csv',index=False)
    g=out.groupby(['n','algoritmo']).agg(mediana_us=('cpu_us_por_tentativa','median'),media_us=('cpu_us_por_tentativa','mean'),amostras=('cpu_us_por_tentativa','size')).reset_index()
    g.to_csv(ROOT/'results'/'resumo_benchmark_markov.csv',index=False)
    info=f'Python: {sys.version.split()[0]}\nNumPy: {np.__version__}\nPandas: {pd.__version__}\nPlataforma: {platform.platform()}\nCPU: {platform.processor() or "não informado"}\nTentativas por execução: {STEPS}; repetições: {REPS}; 10 instâncias por n; tempo process_time_ns.\n'
    (ROOT/'results'/'ambiente_benchmark_markov.txt').write_text(info)
    print('\n'+g.to_string(index=False)); print('\n'+info)
if __name__=='__main__': main()
