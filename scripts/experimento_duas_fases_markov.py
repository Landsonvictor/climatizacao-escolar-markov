"""Experimento reproduzivel: construcao gulosa + busca de desempate por swaps.
Nao acessa nem altera o PostgreSQL. Usa somente dados do CSV existente.
Kernel S: 50% espera + 50% sorteio uniforme de par selecionado/nao selecionado,
rejeita swaps inviaveis; aceita swaps viaveis independentemente da pontuacao.
Alvo: maior matricula dentre solucoes com maximo de escolas.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from experimento_markov_climatizacao import instance
ROOT=Path(__file__).parent.parent

def calc(d,budget):
    d=d.reset_index(drop=True)
    n=len(d); cost=d.custo_misto_estimado.to_numpy(int); stud=d.matriculas.to_numpy(int)
    # fase 1: menor custo, desempate por maior numero de alunos
    order=sorted(range(n),key=lambda i:(cost[i],-stud[i],str(d.codigo_escola.iloc[i])))
    state=0; used=0; trace=[]
    for j in order:
        if used+cost[j]<=budget:
            state|=1<<j; used+=int(cost[j]);trace.append(j)
    k=len(trace)
    states=[]
    for s in range(1<<n):
        if bin(s).count("1") != k:
            continue
        if sum(cost[j] for j in range(n) if s>>j&1)<=budget:states.append(s)
    enroll={s:sum(stud[j] for j in range(n) if s>>j&1) for s in states}
    best=max(enroll.values()); target={s for s in states if enroll[s]==best}
    assert state in enroll
    others=[s for s in states if s not in target]; idx={s:i for i,s in enumerate(others)}
    if state in target:
        t=0.; mean=0.
    else:
        rr=[];cc=[];vv=[]
        for s in others:
            row=idx[s]; selected=[i for i in range(n) if s>>i&1];unselected=[i for i in range(n) if not(s>>i&1)]
            trans={s:0.5}
            for i in selected:
                for j in unselected:
                    dest=s^(1<<i)^(1<<j)
                    if dest not in enroll:dest=s
                    trans[dest]=trans.get(dest,0)+0.5/(k*(n-k))
            for dest,p in trans.items():
                if dest not in target:
                    rr.append(row);cc.append(idx[dest]);vv.append(p)
        Q=coo_matrix((vv,(rr,cc)),shape=(len(others),)*2).tocsr()
        ts=spsolve(eye(len(others),format='csr')-Q,np.ones(len(others)))
        t=float(ts[idx[state]]);mean=float(ts.mean())
    greedy_m=sum(stud[j] for j in trace)
    return {'n':n,'budget':budget,'k':k,'fixed_k_feasible':len(states),'optima_fixed_k':len(target),
            'greedy_students':int(greedy_m),'optimal_students':int(best),'difference_students':int(best-greedy_m),
            'construction_steps':k,'expected_swaps_to_best':t,'expected_total_steps':k+t,
            'greedy_codes':';'.join(str(d.codigo_escola.iloc[i]) for i in trace)}

def main():
    df=pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    rows=[]
    for n in (8,10,12):
        d,b=instance(df,n)
        r=calc(d,b);rows.append(r);print(r,flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'results'/'resultados_duas_fases_markov.csv',index=False)
if __name__=='__main__':main()
