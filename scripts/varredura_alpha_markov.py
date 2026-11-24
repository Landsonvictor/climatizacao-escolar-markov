"""Varredura reprodutivel de P_alpha=(1-alpha)P_U+alpha P_S.
P_U = 0.5 I + 0.5 flip uniforme, P_S=0.5 I + 0.5 swap de par uniforme.
Propostas inviaveis e pares com bits iguais produzem permanencia.
Alvo: solucoes otimas lexicograficas (numero de escolas, matriculas).
Usa CSV e funcoes do experimento anterior. Nao acessa PostgreSQL.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from experimento_markov_climatizacao import instance

ROOT=Path(__file__).parent.parent
ALPHAS=[0,.02,.05,.10,.20,.30,.40,.50,.60,.75,.90]

def build(d,budget):
    n=len(d); costs=d.custo_misto_estimado.to_numpy(dtype=int); students=d.matriculas.to_numpy(dtype=int)
    allstates=np.arange(1<<n,dtype=np.int64)
    bits=np.array([[(int(s)>>j)&1 for j in range(n)] for s in allstates],dtype=np.int8)
    feasible=allstates[(bits@costs)<=budget]
    mapping={int(s):i for i,s in enumerate(feasible)}
    counts=bits[feasible].sum(axis=1)
    enroll=bits[feasible]@students
    bestcount=int(counts.max()); bestenroll=int(enroll[counts==bestcount].max())
    target=set(np.flatnonzero((counts==bestcount)&(enroll==bestenroll)))
    non_target=[k for k in range(len(feasible)) if k not in target]
    local={k:j for j,k in enumerate(non_target)}
    mats=[]
    for op in ['flip','swap']:
        rr=[];cc=[];vv=[]
        for k in non_target:
            s=int(feasible[k]); row=local[k]; trans={k:0.5}
            if op=='flip':
                for i in range(n):
                    dest=mapping.get(s^(1<<i),k)
                    trans[dest]=trans.get(dest,0)+0.5/n
            else:
                for i in range(n):
                    for j in range(i+1,n):
                        ns=s^(1<<i)^(1<<j) if ((s>>i)&1)!=((s>>j)&1) else s
                        dest=mapping.get(ns,k)
                        trans[dest]=trans.get(dest,0)+0.5/(n*(n-1)/2)
            for dest,p in trans.items():
                if dest not in target:
                    rr.append(row);cc.append(local[dest]);vv.append(p)
        mats.append(coo_matrix((vv,(rr,cc)),shape=(len(non_target),)*2).tocsr())
    return mats, local[mapping[0]],len(feasible),bestcount,bestenroll

def main():
    df=pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    rows=[]
    for n in [8,10,12]:
        d,b=instance(df,n)
        (Q_U,Q_S),start,N,k,m=build(d,b)
        I=eye(Q_U.shape[0],format='csr'); ones=np.ones(Q_U.shape[0])
        for alpha in ALPHAS:
            Q=(1-alpha)*Q_U+alpha*Q_S
            t=spsolve(I-Q,ones)
            rows.append(dict(n=n,orcamento_reais=b,estados_viaveis=N,alpha=alpha,tempo_vazio=float(t[start]),tempo_medio=float(t.mean()),escolas_otimas=k,matriculas_otimas=m))
        print('instancia',n,'tempos',[(r['alpha'],round(r['tempo_vazio'],2)) for r in rows if r['n']==n],flush=True)
    out=pd.DataFrame(rows)
    out.to_csv(ROOT/'results'/'resultados_varredura_alpha_markov.csv',index=False)
    summary=[]
    for n,g in out.groupby('n'):
        best=g.loc[g.tempo_vazio.idxmin()]; base=g.loc[g.alpha==0].iloc[0]
        summary.append(dict(n=n,alpha_melhor_na_grade=best.alpha,tempo_melhor=best.tempo_vazio,tempo_flip=base.tempo_vazio,variacao_pct=100*(best.tempo_vazio/base.tempo_vazio-1)))
    pd.DataFrame(summary).to_csv(ROOT/'results'/'resumo_varredura_alpha_markov.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__': main()
