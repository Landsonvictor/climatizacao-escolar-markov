"""Execucoes completas e pareadas ate o otimo nas 30 instancias de validacao.
Use: python simular_execucoes_completas_markov.py
Lê data/cenario_misto_climatizacao_2025.csv e grava em results/.
Cronometra CPU de simulacao incluindo diagnosticos e cache, EXCLUINDO
construcao inicial da amostra e calculo do alvo otimo exato (metodo de referencia).
"""
from pathlib import Path
from itertools import combinations
import math, random, time, platform, sys
import numpy as np
import pandas as pd
from validacao_independente_markov import sample_holdout
from comparar_operadores_swap_markov import instance

ROOT=Path(__file__).resolve().parent.parent
REPS=30
MAX_STEPS=25000
SEED=2026110706

def assess(state, costs, mats, budget, mode):
    n=len(costs)
    yes=[i for i in range(n) if state>>i&1]
    no=[i for i in range(n) if not(state>>i&1)]
    cost=sum(costs[i] for i in yes)
    value=sum(mats[i] for i in yes)
    improvement=False
    feasible1=0
    for i in yes:
        for j in no:
            if cost-costs[i]+costs[j]<=budget:
                feasible1+=1
                if value-mats[i]+mats[j]>value:
                    improvement=True
    if mode=='adapt':
        return 2 if not improvement else 1
    # Regra de mobilidade: R >= .2 e ao menos uma troca 2-por-2 viavel.
    tot1=len(yes)*len(no)
    tot2=math.comb(len(yes),2)*math.comb(len(no),2)
    if improvement or not feasible1 or not tot2:
        return 1
    feasible2=0
    for rem in combinations(yes,2):
        r=cost-costs[rem[0]]-costs[rem[1]]
        for add in combinations(no,2):
            feasible2+= r+costs[add[0]]+costs[add[1]]<=budget
    ratio=(feasible2/tot2)/(feasible1/tot1) if tot1 else 0
    return 2 if feasible2 and ratio>=.20 else 1

def run(start,target,costs,mats,budget,mode,seed):
    rng=random.Random(seed)
    n=len(costs)
    state=start
    steps=0
    cache={}
    cache_misses=0
    t0=time.process_time_ns()
    while state not in target and steps<MAX_STEPS:
        steps+=1
        if mode=='1swap':j=1
        else:
            if state not in cache:
                cache[state]=assess(state,costs,mats,budget,mode)
                cache_misses+=1
            j=cache[state]
        if rng.random()<.5:
            yes=[i for i in range(n) if state>>i&1]
            no=[i for i in range(n) if not(state>>i&1)]
            if len(yes)>=j and len(no)>=j:
                rm=rng.sample(yes,j)
                add=rng.sample(no,j)
                new=state
                spent=sum(costs[i] for i in yes)
                for i in rm:
                    new^=1<<i;spent-=costs[i]
                for i in add:
                    new^=1<<i;spent+=costs[i]
                if spent<=budget:state=new
    cpu_ms=(time.process_time_ns()-t0)/1e6
    return steps,cpu_ms,state in target,cache_misses

def main():
    df=pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    rows=[]
    for n in (8,10,12):
        for rep in range(10):
            sub,b=sample_holdout(df,n,rep)
            _,k,states,target,start=instance(sub,b)
            costs=sub.custo_misto_estimado.to_numpy(int).tolist()
            mats=sub.matriculas.to_numpy(int).tolist()
            for r in range(REPS):
                seed=SEED+100000*n+1000*rep+r
                for mode in ('1swap','adapt','mobilidade'):
                    attempts,cpu,success,misses=run(start,target,costs,mats,b,mode,seed)
                    rows.append(dict(n=n,caso=rep+1,repeticao=r+1,semente=seed,algoritmo=mode,orcamento=b,escolas_otimas=k,inicio_otimo=start in target,tentativas=attempts,cpu_ms=cpu,sucesso=success,diagnosticos_cache=misses,limite_tentativas=MAX_STEPS))
        print(f'Concluidas instancias n={n}',flush=True)
    raw=pd.DataFrame(rows)
    raw.to_csv(ROOT/'results'/'execucoes_completas_markov.csv',index=False)
    summary=raw.groupby(['n','algoritmo']).agg(execucoes=('tentativas','size'),sucessos=('sucesso','sum'),mediana_tentativas=('tentativas','median'),media_tentativas=('tentativas','mean'),mediana_cpu_ms=('cpu_ms','median'),media_cpu_ms=('cpu_ms','mean'),media_diagnosticos=('diagnosticos_cache','mean')).reset_index()
    summary['taxa_sucesso_pct']=100*summary.sucessos/summary.execucoes
    summary.to_csv(ROOT/'results'/'resumo_execucoes_completas_markov.csv',index=False)
    env=f'Python {sys.version.split()[0]}; NumPy {np.__version__}; pandas {pd.__version__}; {platform.platform()}\nReps={REPS} limite={MAX_STEPS}; tempo de CPU process_time_ns; alvo calculado antes da cronometragem.\nCadeia: hold de 50%, sorteio de swaps e rejeicao por orcamento. Inicio guloso.\nTaxa de sucesso dentro do limite, nao probabilidade exata de atingir o otimo.\n'
    (ROOT/'results'/'protocolo_execucoes_completas_markov.txt').write_text(env,encoding='utf-8')
    print(summary.to_string(index=False),flush=True)
    print(env)
if __name__=='__main__':main()
