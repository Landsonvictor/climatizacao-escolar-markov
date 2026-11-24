"""Teste pre-registrado de regra baseada em mobilidade, com calibracao apenas no desenvolvimento.
Dataset: cenario_misto_climatizacao_2025.csv. Nenhuma modificacao ao PostgreSQL.
O oraculo para avaliar hitting time serve apenas para medir desempenho, nao para decidir operadores.
Tempo inclui rejeicoes/holding; custo de diagnostico de vizinhancas nao incluso.
"""
from pathlib import Path
import numpy as np, pandas as pd
from comparar_30_instancias_markov import sample_instance
from comparar_operadores_swap_markov import instance, kernel, expected_time
ROOT=Path(__file__).resolve().parent.parent
THRESHOLDS=(0., 0.10, 0.20, 0.30, 0.50, 1.0)
NEW_SEED=20270129

def sample_new(df,n,rep):
    rng=np.random.default_rng(NEW_SEED+1000*n+rep)
    ix=np.sort(rng.choice(len(df),n,replace=False))
    sub=df.iloc[ix].copy().reset_index(drop=True)
    budget=int(round(sub.custo_misto_estimado.sum()*.4/1000))*1000
    return sub,budget

def evaluate(sub,b,n,rep,group,thresholds):
    _,k,states,target,start=instance(sub,b)
    p1=kernel(states,n,k,1);p2=kernel(states,n,k,2)
    m=sub.matriculas.to_numpy(int)
    vals={s:int(sum(m[i] for i in range(n) if (s>>i)&1)) for s in states}
    base=expected_time(states,target,start,p1)
    v1={s:sum(p for t,p in p1[s].items() if t!=s) for s in states}
    v2={s:sum(p for t,p in p2[s].items() if t!=s) for s in states}
    triggered={s: (s not in target and not any(t!=s and vals[t]>vals[s] and p>0 for t,p in p1[s].items())) for s in states}
    out=[]
    for thr in thresholds:
        adapt = {
            s: (
                p2[s]
                if triggered[s]
                and v2[s] > 0
                and v2[s] >= thr * v1[s] - 1e-12
                else p1[s]
            )
            for s in states
        }
        time=expected_time(states,target,start,adapt)
        out.append(dict(conjunto=group,n=n,caso=rep+1,seed=(NEW_SEED+1000*n+rep if group=='novo_teste' else 20261107+1000*n+rep),estados=len(states),k=k,limiar=thr,tempo_1swap=base,tempo_regra=time,ganho_pct=(100*(base-time)/base if base>1e-9 and np.isfinite(time) else (0. if base==time==0 else np.nan)),ativacoes=sum(adapt[s] is p2[s] for s in states)))
    return out

def main():
    df=pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    rows=[]
    for n in (8,10,12):
        for rep in range(10):
            sub,b=sample_instance(df,n,rep)
            rows.extend(evaluate(sub,b,n,rep,'desenvolvimento',THRESHOLDS))
        print('Desenvolvimento',n,flush=True)
    dev=pd.DataFrame(rows)
    summary=dev.groupby('limiar').apply(lambda x: pd.Series(dict(ganho_medio=x.ganho_pct.mean(),melhorias=(x.ganho_pct>1e-7).sum(),pioras=(x.ganho_pct< -1e-7).sum(),empates=(abs(x.ganho_pct)<=1e-7).sum(),infinito=(~np.isfinite(x.tempo_regra)).sum())),include_groups=False).reset_index()
    print('CALIBRACAO\n',summary.to_string(index=False),flush=True)
    # Seleciona limiar SEM consultar o novo conjunto; se empate, prefere limiar maior (menos alteracoes)
    valid=summary[summary.infinito==0]
    best=float(valid.sort_values(['ganho_medio','limiar'],ascending=[False,False]).iloc[0].limiar)
    print('LIMIAR CONGELADO',best,flush=True)
    for n in (8,10,12):
        for rep in range(10):
            sub,b=sample_new(df,n,rep)
            rows.extend(evaluate(sub,b,n,rep,'novo_teste',(best,)))
        print('Teste novo',n,flush=True)
    result=pd.DataFrame(rows)
    result.to_csv(ROOT/'results'/'resultados_regra_mobilidade.csv',index=False)
    summary.to_csv(ROOT/'results'/'calibracao_regra_mobilidade.csv',index=False)
    hold=result[result.conjunto=='novo_teste'].copy()
    def summarize(g):
        return dict(instancias=len(g),melhorias=int((g.ganho_pct>1e-7).sum()),pioras=int((g.ganho_pct< -1e-7).sum()),empates=int((abs(g.ganho_pct)<=1e-7).sum()),ganho_medio_pct=float(g.ganho_pct.mean()),ganho_mediano_pct=float(g.ganho_pct.median()),infinito=int((~np.isfinite(g.tempo_regra)).sum()))
    sm=pd.DataFrame([dict(grupo=str(n),**summarize(g)) for n,g in hold.groupby('n')]+[dict(grupo='total',**summarize(hold))])
    sm.to_csv(ROOT/'results'/'validacao_nova_regra_mobilidade.csv',index=False)
    print('TESTE INDEPENDENTE\n',sm.to_string(index=False),flush=True)
if __name__=='__main__':main()
