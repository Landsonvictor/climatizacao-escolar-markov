"""Decomposicao exata (ate erro numerico) do ganho de hitting time.
Uso: python decompor_ganho_adaptativo_markov.py
Entrada: cenario_misto_climatizacao_2025.csv e scripts de base.
Saida: CSVs diagnosticos. Nao acessa banco de dados.
"""
from pathlib import Path
from collections import deque
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import splu
from comparar_30_instancias_markov import sample_instance
from comparar_operadores_swap_markov import instance, kernel
ROOT=Path(__file__).resolve().parent.parent

def reachable(trans,start):
    seen={start}; todo=[start]
    while todo:
        s=todo.pop()
        for d,p in trans[s].items():
            if p>1e-14 and d not in seen:
                seen.add(d);todo.append(d)
    return seen

def build_system(trans, non, index):
    rr=[];cc=[];vv=[]
    for s in non:
        for d,p in trans[s].items():
            if d in index and p:
                rr.append(index[s]);cc.append(index[d]);vv.append(p)
    return eye(len(non),format='csc')-coo_matrix((vv,(rr,cc)),shape=(len(non),len(non))).tocsc()

def analyze(sub,b,n,rep):
    _,k,states,target,start=instance(sub,b)
    if start in target:return dict(n=n,rep=rep,estado_inicial_otimo=True,tempo_1swap=0.,tempo_adaptativo=0.,ganho=0.,residuo_identidade=0.,estados_ativados=0,estados_visitados_ativados=0),[]
    mats=sub.matriculas.to_numpy(int)
    score={s:sum(int(mats[i]) for i in range(n) if s>>i&1) for s in states}
    p1=kernel(states,n,k,1);p2=kernel(states,n,k,2)
    active={s:not any(v!=s and p>0 and score[v]>score[s] for v,p in p1[s].items()) for s in states}
    pa={s:(p2[s] if active[s] else p1[s]) for s in states}
    # Full 1-swap state graph is connected; adaptive graph checked for reachability.
    r=reachable(pa,start);non=sorted(r-set(target));idx={s:i for i,s in enumerate(non)}
    A=build_system(pa,non,idx);A1=build_system(p1,non,idx)
    # All p1 paths from reached states remain in reached set in this empirically tested dataset?
    # For safe baseline t1 use full graph reachable under 1-swap from start (possibly larger).
    r1=reachable(p1,start); non1=sorted(r1-set(target)); idx1={s:i for i,s in enumerate(non1)}
    fact1=splu(build_system(p1,non1,idx1)); t1_all=fact1.solve(np.ones(len(non1)))
    t1={s:float(t1_all[idx1[s]]) for s in non1}
    for s in target:t1[s]=0.
    assert all(s in t1 for s in non)
    fact=splu(A)
    ta=fact.solve(np.ones(len(non)))
    # expected occupation counts from start: solve A^T v=e_start
    e=np.zeros(len(non));e[idx[start]]=1.
    occupation=fact.solve(e,trans='T')
    rows=[]
    for s in non:
        # (P_ad-P1)t1, states in target have value zero.
        def expectation(p):
            return sum(prob*t1[d] for d,prob in p.items() if prob and d!=s) + p.get(s,0)*t1[s]
        delta=expectation(pa[s])-expectation(p1[s])
        contrib=float(occupation[idx[s]]*delta)
        rows.append(dict(n=n,rep=rep,estado=s,ativo_2swap=active[s],visitas_esperadas=float(occupation[idx[s]]),delta_local=delta,contribuicao_para_tadapt_menos_t1=contrib,melhoria_local=delta< -1e-8,prejuizo_local=delta>1e-8))
    sumdelta=sum(z['contribuicao_para_tadapt_menos_t1'] for z in rows)
    gain=float(t1[start]-ta[idx[start]])
    # t_ad - t1 = G_ad (Q_ad-Q1) t1
    resid=float(-gain-sumdelta)
    summary=dict(n=n,rep=rep,estado_inicial_otimo=False,tempo_1swap=t1[start],tempo_adaptativo=float(ta[idx[start]]),ganho= gain,ganho_pct=100*gain/t1[start],residuo_identidade=resid,estados_ativados=sum(active.values()),estados_visitados_ativados=sum(1 for z in rows if z['ativo_2swap']),contribuicao_positiva=sum(z['contribuicao_para_tadapt_menos_t1'] for z in rows if z['contribuicao_para_tadapt_menos_t1']>1e-8),contribuicao_negativa=sum(z['contribuicao_para_tadapt_menos_t1'] for z in rows if z['contribuicao_para_tadapt_menos_t1']< -1e-8))
    return summary,rows

def main():
    df=pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    sums=[];details=[]
    for n in (8,10,12):
        for r in range(10):
            sub,b=sample_instance(df,n,r)
            s,rows=analyze(sub,b,n,r+1)
            sums.append(s);details+=rows
            print('n',n,'rep',r+1,'gain',round(s['ganho'],6),'residual',round(s['residuo_identidade'],9),flush=True)
    sf=pd.DataFrame(sums);det=pd.DataFrame(details)
    sf.to_csv(ROOT/'results'/'decomposicao_ganho_30_instancias.csv',index=False)
    det.to_csv(ROOT/'results'/'contribuicoes_estados_markov.csv',index=False)
    pos=sf[sf.ganho>1e-6]
    print('Validated gains:',len(pos),'of',len(sf),'max residual:',sf.residuo_identidade.abs().max())
    print('Gain median positive',pos.ganho_pct.median() if len(pos) else None,'range',pos.ganho_pct.min() if len(pos) else None,pos.ganho_pct.max() if len(pos) else None)
    print('States with negative delta',sum(det.delta_local< -1e-8),'positive',sum(det.delta_local>1e-8))
    print('Top contributions',det.nsmallest(5,'contribuicao_para_tadapt_menos_t1')[['n','rep','estado','visitas_esperadas','delta_local','contribuicao_para_tadapt_menos_t1']].to_string(index=False))
if __name__=='__main__':main()
