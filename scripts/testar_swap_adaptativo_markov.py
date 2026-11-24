"""Compara operador adaptativo de 1/2 swaps, 30 instancias reais amostradas.
Mesmas instancias, orcamentos, estado inicial e custo por tentativa dos experimentos anteriores.
Regra: se ha troca 1-swap VIAVEL que aumenta matriculas, usar somente 1-swap;
caso contrario usar (1-beta)*1-swap + beta*2-swap. Propostas rejeitadas e espera contam.
Todas as transicoes sao livres (nao exigem melhoria); condicao so controla a mistura.
Executar na pasta: python testar_swap_adaptativo_markov.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from comparar_30_instancias_markov import sample_instance
from comparar_operadores_swap_markov import instance, kernel, expected_time
ROOT=Path(__file__).resolve().parent.parent
BETAS=(0.,.1,.25,.5,.75,.9,1.)

def run():
    df=pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    rows=[]
    for n in (8,10,12):
        for rep in range(10):
            sub,b=sample_instance(df,n,rep)
            _,k,states,target,start=instance(sub,b)
            t1=kernel(states,n,k,1)
            t2=kernel(states,n,k,2)
            mats=sub.matriculas.to_numpy(int)
            value={s:sum(int(mats[i]) for i in range(n) if s>>i&1) for s in states}
            improvements={s: any(t!=s and value[t]>value[s] and p>0 for t,p in t1[s].items()) for s in states}
            base=expected_time(states,target,start,t1)
            for beta in BETAS:
                trans={}
                for s in states:
                    mix=0. if improvements[s] else beta
                    trans[s]={d:(1-mix)*t1[s].get(d,0.)+mix*t2[s].get(d,0.) for d in t1[s].keys()|t2[s].keys()}
                t=expected_time(states,target,start,trans)
                rows.append(dict(n=n,rep=rep+1,orcamento=b,k=k,estados_k=len(states),inicio_otimo=start in target,beta=beta,tempo_1swap=base,tempo_adaptativo=t,razao_tempo=(t/base if base>0 else np.nan),melhoria_pct=(100*(base-t)/base if base>0 else np.nan),estados_sem_melhoria_1swap=sum(not v for v in improvements.values())))
            print('n',n,'rep',rep+1,'base',round(base,2),'best',min((r['tempo_adaptativo'],r['beta']) for r in rows[-len(BETAS):]),flush=True)
    out=pd.DataFrame(rows)
    out.to_csv(ROOT/'results'/'resultados_swap_adaptativo_30_instancias.csv',index=False)
    summary=[]
    for (n,beta),g in out.groupby(['n','beta']):
        nonzero=g[g.tempo_1swap>1e-10]
        summary.append(dict(n=n,beta=beta,instancias=len(g),inicio_ja_otimo=int(g.inicio_otimo.sum()),mediana_base=float(g.tempo_1swap.median()),mediana_adaptativo=float(g.tempo_adaptativo.median()),ganhou=int((g.tempo_adaptativo<g.tempo_1swap-1e-7).sum()),perdeu=int((g.tempo_adaptativo>g.tempo_1swap+1e-7).sum()),empatou=int((abs(g.tempo_adaptativo-g.tempo_1swap)<=1e-7).sum()),tempo_infinito=int(np.isinf(g.tempo_adaptativo).sum()),mediana_reducao_pct=float(nonzero.melhoria_pct.median()) if len(nonzero) else np.nan))
    sm=pd.DataFrame(summary)
    sm.to_csv(ROOT/'results'/'resumo_swap_adaptativo_30_instancias.csv',index=False)
    print('\nRESUMO\n',sm.to_string(index=False))
    print('\nOVERALL')
    for beta,g in out.groupby('beta'):
        print(beta,'wins',int((g.tempo_adaptativo<g.tempo_1swap-1e-7).sum()),'losses',int((g.tempo_adaptativo>g.tempo_1swap+1e-7).sum()),'finite',int(np.isfinite(g.tempo_adaptativo).sum()),'medians',g.tempo_1swap.median(),g.tempo_adaptativo.median())

if __name__=='__main__':run()
