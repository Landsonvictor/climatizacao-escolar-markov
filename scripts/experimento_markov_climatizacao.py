"""Experimento exato de primeira chegada em instancias pequenas.
Uso: python experimento_markov_climatizacao.py
Le somente o CSV do cenario misto. Nao acessa nem altera PostgreSQL.
O alvo e o conjunto de otimos lexicograficos (escolas, matriculas).
Kernel U: 50% permanencia + 50% tentativa de flip uniforme, rejeitando inviaveis.
Kernel M: 50% permanencia + 25% tentativa de flip + 25% tentativa de swap;
swap: par nao ordenado de indices uniformemente sorteado, so altera bits diferentes;
rejeita propostas inviaveis. Ambos sao ergodicos no espaco viavel.
"""
from pathlib import Path
import csv
import numpy as np
import pandas as pd
from scipy.sparse import lil_matrix, eye
from scipy.sparse.linalg import spsolve

BASE=Path(__file__).resolve().parent.parent / 'data' / 'cenario_misto_climatizacao_2025.csv'
OUT=Path(__file__).parent.parent
SEED=20261107

def instance(df,n):
    # Amostragem reprodutivel, independente da ordem original da tabela.
    rng=np.random.default_rng(SEED+n)
    ix=np.sort(rng.choice(len(df),n,replace=False))
    d=df.iloc[ix].reset_index(drop=True).copy()
    budget=int(round(d.custo_misto_estimado.sum()*0.4/1000))*1000
    return d,budget

def analyze(d,budget):
    n=len(d); costs=d.custo_misto_estimado.to_numpy(dtype=int); students=d.matriculas.to_numpy(dtype=int)
    bit=np.array([[(s>>i)&1 for i in range(n)] for s in range(1<<n)],dtype=int)
    expenses=bit@costs; feasible=np.flatnonzero(expenses<=budget)
    S=len(feasible); id_map={int(s):i for i,s in enumerate(feasible)}
    counts=bit[feasible].sum(axis=1); enroll=bit[feasible]@students
    best=(int(counts.max()),int(enroll[counts==counts.max()].max()))
    targets=np.flatnonzero((counts==best[0])&(enroll==best[1])); target=set(map(int,targets))
    unknown=np.array([k for k in range(S) if k not in target],dtype=int)
    loc={int(k):j for j,k in enumerate(unknown)}
    if not len(unknown): return None
    result={}
    for mode in ['flip','misto']:
        Q=lil_matrix((len(unknown),len(unknown)),dtype=float)
        for k in unknown:
            s=int(feasible[k]); row=loc[int(k)]
            transitions={int(k):0.5}
            flip_weight=0.5 if mode=='flip' else 0.25
            for i in range(n):
                ns=s^(1<<i)
                dest=id_map.get(ns,int(k))
                transitions[dest]=transitions.get(dest,0)+flip_weight/n
            if mode=='misto':
                for i in range(n):
                    for j in range(i+1,n):
                        if ((s>>i)&1)!=((s>>j)&1):
                            ns=s^(1<<i)^(1<<j)
                            dest=id_map.get(ns,int(k))
                        else: dest=int(k)
                        transitions[dest]=transitions.get(dest,0)+0.25/(n*(n-1)/2)
            assert abs(sum(transitions.values())-1)<1e-10
            for dest,prob in transitions.items():
                if dest not in target: Q[row,loc[dest]]+=prob
        t=spsolve(eye(len(unknown),format='csr')-Q.tocsr(),np.ones(len(unknown)))
        result[mode]={'t_vazio':float(t[loc[id_map[0]]]),'t_medio':float(t.mean())}
    return {'estados_viaveis':S,'otimos':len(targets),'max_escolas':best[0], 'max_matriculas':best[1], **result}

def main():
    df=pd.read_csv(BASE,dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    rows=[]; subsets=[]
    for n in [8,10,12]:
        d,budget=instance(df,n)
        res=analyze(d,budget)
        row={'n':n,'orcamento_reais':budget,'estados_viaveis':res['estados_viaveis'],
             'solucoes_otimas':res['otimos'],'escolas_otimas':res['max_escolas'],'matriculas_otimas':res['max_matriculas'],
             'tempo_vazio_flip':res['flip']['t_vazio'],'tempo_vazio_misto':res['misto']['t_vazio'],
             'tempo_medio_flip':res['flip']['t_medio'],'tempo_medio_misto':res['misto']['t_medio'],
             'variacao_pct_vazio':100*(res['misto']['t_vazio']/res['flip']['t_vazio']-1),
             'variacao_pct_medio':100*(res['misto']['t_medio']/res['flip']['t_medio']-1)}
        rows.append(row)
        d['instancia_n']=n;d['orcamento_instancia']=budget
        subsets.append(d)
        print(row)
    pd.DataFrame(rows).to_csv(OUT/'results'/'resultados_markov_instancias.csv',index=False)
    pd.concat(subsets).to_csv(OUT/'results'/'escolas_instancias_markov.csv',index=False)
if __name__=='__main__': main()
