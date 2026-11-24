"""Independent holdout validation for beta=.90, with full Markov checks.
No historical file is overwritten. Run from the root with historical source scripts.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from comparar_operadores_swap_markov import instance, kernel, expected_time
from validacao_independente_markov import sample_holdout, SEED_HOLDOUT
from verificar_ergodicidade_absorcao import analise_cadeia

ROOT = Path(__file__).resolve().parent.parent
BETA = 0.90

def run():
    df = pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv', dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    records=[]
    for n in (8,10,12):
        for rep in range(10):
            sub,b=sample_holdout(df,n,rep)
            _,k,states,target,start=instance(sub,b)
            p1=kernel(states,n,k,1)
            p2=kernel(states,n,k,2)
            m=sub.matriculas.to_numpy(dtype=int)
            values={s:sum(int(m[i]) for i in range(n) if (s>>i)&1) for s in states}
            trigger={s:not any(t!=s and p>0 and values[t]>values[s] for t,p in p1[s].items()) for s in states}
            adapt={}
            for s in states:
                w=BETA if trigger[s] else 0.
                adapt[s]={t:(1-w)*p1[s].get(t,0.)+w*p2[s].get(t,0.) for t in p1[s].keys()|p2[s].keys()}
            audit=analise_cadeia(states,target,start,adapt)
            assert audit['irreducivel'] and audit['aperiodica']
            assert abs(audit['prob_absorcao_total']-1)<1e-7
            t1=expected_time(states,target,start,p1)
            ta=expected_time(states,target,start,adapt)
            assert np.isclose(ta,audit['tempo_absorcao'],rtol=1e-7,atol=1e-7)
            gain=(100*(t1-ta)/t1) if t1>1e-10 else 0.
            records.append(dict(n=n,rep=rep+1,seed=SEED_HOLDOUT+1000*n+rep,orçamento=b,k=k,estados=len(states),inicio_otimo=start in target,
                                n_otimos=len(target),estados_gatilho=sum(trigger.values()),beta=BETA,
                                irreducivel=audit['irreducivel'],aperiodica=audit['aperiodica'],min_autotransicao=audit['min_autotransicao'],
                                prob_absorcao=audit['prob_absorcao_total'],tempo_1swap=t1,tempo_adaptativo=ta,ganho_pct=gain,
                                delta=t1-ta,erro_tempo_absorcao=abs(ta-audit['tempo_absorcao'])))
        print(f'Concluidas as 10 instancias independentes de n = {n}',flush=True)
    out=pd.DataFrame(records)
    out.to_csv(ROOT/'results'/'validacao_beta090_30_casos.csv',index=False)
    ag=[]
    for label, group in [(str(n),g) for n,g in out.groupby('n')]+ [('total',out)]:
        dif=group.delta
        ag.append(dict(grupo=label,instancias=len(group),melhorou=int((dif>1e-7).sum()),piorou=int((dif< -1e-7).sum()),empatou=int((abs(dif)<=1e-7).sum()),
                       todas_irredutiveis=bool(group.irreducivel.all()),todas_aperiodicas=bool(group.aperiodica.all()),prob_min_absorcao=float(group.prob_absorcao.min()),
                       ganho_medio_pct=float(group.ganho_pct.mean()),mediana_1swap=float(group.tempo_1swap.median()),mediana_beta090=float(group.tempo_adaptativo.median()),
                       maior_erro_tempo=float(group.erro_tempo_absorcao.max())))
    summary=pd.DataFrame(ag)
    summary.to_csv(ROOT/'results'/'validacao_beta090_resumo.csv',index=False)
    print(summary.to_string(index=False))

if __name__=='__main__':run()
