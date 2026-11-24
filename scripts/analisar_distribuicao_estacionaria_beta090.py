"""Distribuição estacionária de P1 e PA,.90 nas 30 instâncias holdout; sem sobrescrever histórico.
Executar a partir da raiz: python scripts/analisar_distribuicao_estacionaria_beta090.py
Dependências: numpy, pandas, scipy e scripts originais na mesma pasta.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from comparar_operadores_swap_markov import instance, kernel, expected_time
from validacao_independente_markov import sample_holdout, SEED_HOLDOUT

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

BETA = .90

def stationary(states, trans):
    m=len(states)
    if m==1: return np.ones(1), 0.
    ids={s:i for i,s in enumerate(states)}
    rows=[];cols=[];values=[]
    for s in states:
        assert abs(sum(trans[s].values())-1.) < 1e-10
        for t,p in trans[s].items():
            if p:
                rows.append(ids[s]);cols.append(ids[t]);values.append(p)
    P=coo_matrix((values,(rows,cols)), shape=(m,m)).tocsr()
    A=(P.T-eye(m,format='csr')).tolil()
    A[-1,:]=np.ones(m)
    rhs=np.zeros(m);rhs[-1]=1.
    pi=np.asarray(spsolve(A.tocsc(),rhs)).reshape(-1)
    assert pi.min() > -1e-8, (pi.min(),m)
    assert abs(pi.sum()-1)<1e-8
    err=np.max(np.abs(P.T@pi-pi))
    assert err<1e-8,(err,m)
    return pi,err

def main():
    df = pd.read_csv(
        DATA / "cenario_misto_climatizacao_2025.csv",
        dtype={"codigo_escola": str}
    ).sort_values("codigo_escola").reset_index(drop=True)
    reference_path = RESULTS / "validacao_beta090_30_casos.csv"

    if not reference_path.is_file():
        raise FileNotFoundError(
            f"Arquivo de validação não encontrado: {reference_path}"
        )
    reference = pd.read_csv(reference_path)
    records=[]
    details=[]
    for n in (8,10,12):
        for rep in range(10):
            sub,b=sample_holdout(df,n,rep)
            _,k,states,target,start=instance(sub,b)
            one=kernel(states,n,k,1)
            two=kernel(states,n,k,2)
            mats=sub.matriculas.to_numpy(dtype=int)
            utility={s:sum(int(mats[i]) for i in range(n) if s>>i&1) for s in states}
            trigger={s:not any(t!=s and p>0 and utility[t]>utility[s] for t,p in one[s].items()) for s in states}
            adapt={s:{t:(1-(BETA if trigger[s] else 0))*one[s].get(t,0.)+(BETA if trigger[s] else 0)*two[s].get(t,0.) for t in one[s].keys()|two[s].keys()} for s in states}
            pi1,err1=stationary(states,one)
            pia,erra=stationary(states,adapt)
            assert np.max(abs(pi1-1/len(states))) < 1e-8
            tidx=[i for i,s in enumerate(states) if s in target]
            mass1=float(pi1[tidx].sum());massa=float(pia[tidx].sum())
            tv=float(.5*abs(pia-pi1).sum())
            e1=float(np.dot(pi1,np.array([utility[s] for s in states],float)))
            ea=float(np.dot(pia,np.array([utility[s] for s in states],float)))
            h1=expected_time(states,target,start,one)
            ha=expected_time(states,target,start,adapt)
            if reference is not None:
                rr=reference[(reference.n==n)&(reference.rep==rep+1)].iloc[0]
                assert np.isclose(h1,rr.tempo_1swap,atol=1e-6,rtol=1e-8)
                assert np.isclose(ha,rr.tempo_adaptativo,atol=1e-6,rtol=1e-8)
            records.append(dict(n=n,rep=rep+1,seed=SEED_HOLDOUT+1000*n+rep,k=k,estados=len(states),n_otimos=len(target),inicio_otimo=start in target,estados_gatilho=sum(trigger.values()),massa_otimos_1swap=mass1,massa_otimos_adaptativo=massa,delta_massa_otimos=massa-mass1,razao_massa_otimos=massa/mass1,distancia_variacao_total=tv,matriculas_estacionarias_1swap=e1,matriculas_estacionarias_adaptativo=ea,delta_matriculas_estacionarias=ea-e1,tempo_1swap=h1,tempo_adaptativo=ha,ganho_hitting_pct=100*(h1-ha)/h1 if h1 else 0.,erro_pi_1swap=err1,erro_pi_adaptativo=erra))
            for i,s in enumerate(states):
                details.append(dict(n=n,rep=rep+1,estado=s,matriculas=utility[s],otimo=s in target,tem_melhoria_1swap=not trigger[s],pi_1swap=float(pi1[i]),pi_adaptativo=float(pia[i])))
        print('Calculadas 10 instâncias com n=',n,flush=True)
    result=pd.DataFrame(records)
    result.to_csv(
        RESULTS / "distribuicao_estacionaria_beta090_30_instancias.csv",
        index=False
    )

    pd.DataFrame(details).to_csv(
        RESULTS / "distribuicao_estacionaria_beta090_estados.csv",
        index=False
    )
    summary=[]
    for label,g in [(str(n),g) for n,g in result.groupby('n')]+[('total',result)]:
        summary.append(dict(grupo=label,casos=len(g),casos_pia_nao_uniforme=int((g.distancia_variacao_total>1e-8).sum()),casos_massa_otimos_maior=int((g.delta_massa_otimos>1e-8).sum()),casos_massa_otimos_menor=int((g.delta_massa_otimos < -1e-8).sum()),casos_massa_otimos_igual=int((abs(g.delta_massa_otimos)<=1e-8).sum()),media_distancia_variacao_total=float(g.distancia_variacao_total.mean()),mediana_distancia_variacao_total=float(g.distancia_variacao_total.median()),media_delta_massa_otimos_pontos_percentuais=float(100*g.delta_massa_otimos.mean()),media_razao_massa_otimos=float(g.razao_massa_otimos.mean()),media_delta_matriculas_estacionarias=float(g.delta_matriculas_estacionarias.mean()),max_erro_estacionariedade=float(max(g.erro_pi_1swap.max(),g.erro_pi_adaptativo.max()))))
    summary=pd.DataFrame(summary)
    summary.to_csv(
        RESULTS / "distribuicao_estacionaria_beta090_resumo.csv",
        index=False
    )
    print(summary.to_string(index=False))
    print('\nCruzamento massa x hitting:')
    print(pd.crosstab(np.sign(np.round(result.delta_massa_otimos,10)),np.sign(np.round(result.ganho_hitting_pct,9))).to_string())
if __name__=='__main__':main()
