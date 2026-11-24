"""Diagnostico reproduzivel das 10 armadilhas: escape a matriculas superiores.
Executar: python analisar_escape_armadilhas_markov.py
Somente CSVs locais; nao altera banco. Tempo mede propostas, com espera/rejeicoes.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from collections import deque, defaultdict
from comparar_30_instancias_markov import sample_instance
from comparar_operadores_swap_markov import instance, kernel, expected_time
ROOT=Path(__file__).resolve().parent.parent

def reachable(trans,start):
    visited={start}; stack=[start]
    while stack:
        s=stack.pop()
        for v,p in trans[s].items():
            if p>1e-14 and v not in visited:
                visited.add(v);stack.append(v)
    return visited

def reverse_target_reachable(trans,targets):
    rev=defaultdict(set)
    for a,probs in trans.items():
        for b,p in probs.items():
            if b!=a and p>1e-14:rev[b].add(a)
    visited=set(targets);stack=list(targets)
    while stack:
        for v in rev[stack.pop()]:
            if v not in visited:visited.add(v);stack.append(v)
    return visited

def run():
    df=pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    traps=pd.read_csv(ROOT/'results'/'armadilhas_1swap_2swap.csv')
    rows=[]; checks=[]
    groups={(int(n),int(rep)):g for (n,rep),g in traps.groupby(['n','rep'])}
    for n in (8,10,12):
        for rep0 in range(10):
            sub,B=sample_instance(df,n,rep0)
            _,k,states,target,start=instance(sub,B)
            mats=sub.matriculas.to_numpy(dtype=int)
            score={s:sum(int(mats[i]) for i in range(n) if (s>>i)&1) for s in states}
            t1=kernel(states,n,k,1);t2=kernel(states,n,k,2)
            has_improvement={s: any(v!=s and p>0 and score[v]>score[s] for v,p in t1[s].items()) for s in states}
            adaptive={s:(t1[s] if has_improvement[s] else t2[s]) for s in states}
            reachable_states=reachable(adaptive,start)
            co=reverse_target_reachable(adaptive,target)
            checks.append(dict(n=n,rep=rep0+1,estados=len(states),estados_alcancaveis=len(reachable_states),todos_alcancaveis_podem_atingir_otimo=reachable_states.issubset(co),inicio_otimo=start in target,tempo_global_adaptativo=expected_time(states,target,start,adaptive)))
            key=(n,rep0+1)
            if key not in groups:continue
            for r in groups[key].itertuples(index=False):
                s=int(r.estado)
                improved={v for v in states if score[v]>score[s]}
                assert s not in target and not has_improvement[s]
                direct_p1=sum(p for v,p in t1[s].items() if v in improved)
                direct_p2=sum(p for v,p in t2[s].items() if v in improved)
                # Exact first passage to any better state, allowing nonmonotone intermediate moves.
                tau1=expected_time(states,improved,s,t1)
                tau2=expected_time(states,improved,s,t2)
                tauadapt=expected_time(states,improved,s,adaptive)
                rows.append(dict(n=n,rep=rep0+1,estado=s,matriculas_iniciais=score[s],lacuna_ate_otimo=int(r.lacuna_matriculas),vizinhos_1swap=int(r.vizinhos_1swap_viaveis),vizinhos_2swap=int(r.vizinhos_2swap_viaveis),prob_melhoria_direta_1swap=direct_p1,prob_melhoria_direta_2swap=direct_p2,tempo_esperado_melhoria_1swap=tau1,tempo_esperado_melhoria_2swap=tau2,tempo_esperado_melhoria_adaptativo=tauadapt))
    a=pd.DataFrame(rows);c=pd.DataFrame(checks)
    a.to_csv(ROOT/'results'/'tempo_escape_armadilhas_markov.csv',index=False)
    c.to_csv(ROOT/'results'/'verificacao_alcancabilidade_adaptativo.csv',index=False)
    print('ARMADILHAS',len(a));print(a.to_string(index=False,float_format=lambda v:f'{v:.4f}'))
    print('ESTADOS ALCANCAVEIS',len(c),'com garantia',sum(c.todos_alcancaveis_podem_atingir_otimo))
    print('Adaptativo melhor que 1swap (escape)',sum(a.tempo_esperado_melhoria_adaptativo<a.tempo_esperado_melhoria_1swap-1e-7))
    print('2swap isolado inf',sum(np.isinf(a.tempo_esperado_melhoria_2swap)))
    print('medianas',a[['tempo_esperado_melhoria_1swap','tempo_esperado_melhoria_2swap','tempo_esperado_melhoria_adaptativo']].replace(np.inf,np.nan).median().to_dict())
if __name__=='__main__':run()
