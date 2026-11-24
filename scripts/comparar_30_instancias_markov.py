"""30 instancias pequenas, calculos exatos de hitting time e risco de otimos locais.
Le apenas cenario_misto_climatizacao_2025.csv; nao acessa banco de dados.
Definicao de passo: uma tentativa de transicao, incluindo espera/rejeicao.
Flip: 1/2 espera, 1/2 escolhe um bit aleatorio e rejeita custo inviavel.
Swap: 1/2 espera, 1/2 escolhe uniformemente par selecionado-nao selecionado,
  rejeita custo inviavel, aceita independentemente das matriculas.
Melhoria: parte do guloso de menor custo; a cada mudanca efetiva, sorteia
  uniformemente os swaps viaveis que ESTRITAMENTE melhoram matriculas;
  para na ausencia de vizinhos melhores. Probabilidade de atingir otimo global
  calculada por recursao exata no DAG de melhorias.
"""
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

SEED = 20261107

def sample_instance(df, n, rep):
    rng=np.random.default_rng(SEED+1000*n+rep)
    ix=np.sort(rng.choice(len(df),n,replace=False))
    subset=df.iloc[ix].copy().reset_index(drop=True)
    budget=int(round(subset.custo_misto_estimado.sum()*0.4/1000))*1000
    return subset,budget

def solve_hitting(states, target, start, trans):
    transient=[s for s in states if s not in target]
    if start in target:return 0.0
    ids={s:i for i,s in enumerate(transient)}
    rr=[];cc=[];vv=[]
    for s in transient:
        for dst,p in trans(s).items():
            if dst in ids:
                rr.append(ids[s]);cc.append(ids[dst]);vv.append(p)
    q=coo_matrix((vv,(rr,cc)),shape=(len(ids),len(ids))).tocsr()
    z=spsolve(eye(len(ids),format='csr')-q,np.ones(len(ids)))
    return float(z[ids[start]])

def calc(data,budget):
    costs=data.custo_misto_estimado.to_numpy(dtype=int)
    matriculas=data.matriculas.to_numpy(dtype=int)
    n=len(costs)
    bits=np.arange(1<<n,dtype=np.int64)
    cost=np.zeros(1<<n,dtype=np.int64);enr=np.zeros(1<<n,dtype=np.int64);cnt=np.zeros(1<<n,dtype=np.int16)
    for i in range(n):
        on=(bits & (1<<i))!=0
        cost+=on*costs[i]; enr+=on*matriculas[i];cnt+=on
    states=[int(s) for s in bits[cost<=budget]]
    feasible=set(states)
    maxk=max(int(cnt[s]) for s in states)
    best=max(int(enr[s]) for s in states if cnt[s]==maxk)
    target={s for s in states if cnt[s]==maxk and enr[s]==best}
    order=sorted(range(n),key=lambda i:(costs[i],-matriculas[i],str(data.codigo_escola.iloc[i])))
    greedy=0;used=0
    for i in order:
        if used+costs[i]<=budget:
            greedy |=1<<i; used+=int(costs[i])
    assert int(cnt[greedy])==maxk
    fixed=[s for s in states if cnt[s]==maxk]
    fixedset=set(fixed)
    # Pre-calculate candidate transitions
    fliptrans={}
    for s in states:
        p=defaultdict(float);p[s]+=0.5
        for i in range(n):
            ds=s^(1<<i)
            p[ds if ds in feasible else s]+=0.5/n
        fliptrans[s]=dict(p)
    swaptrans={}
    improving={}
    for s in fixed:
        sel=[i for i in range(n) if s>>i&1]
        unsel=[i for i in range(n) if not(s>>i&1)]
        p=defaultdict(float);p[s]+=0.5
        good=[]
        if sel and unsel:
            w=0.5/(len(sel)*len(unsel))
            for i in sel:
                for j in unsel:
                    ds=s^(1<<i)^(1<<j)
                    if ds not in fixedset:ds=s
                    p[ds]+=w
                    if ds!=s and enr[ds]>enr[s]:good.append(ds)
        else:p[s]+=.5
        swaptrans[s]=dict(p)
        improving[s]=good
    flip=solve_hitting(states,target,0,lambda s:fliptrans[s])
    swap=solve_hitting(fixed,target,greedy,lambda s:swaptrans[s])
    # Strict improvement: finite path of accepted improvements, no worse moves.
    # Dynamic programming weighted uniformly over improving swaps.
    reach={}
    for s in sorted(fixed,key=lambda z:int(enr[z]),reverse=True):
        if s in target:reach[s]=1.0
        elif not improving[s]:reach[s]=0.0
        else:reach[s]=sum(reach[t] for t in improving[s])/len(improving[s])
    traps=[s for s in fixed if s not in target and not improving[s]]
    return dict(n=n,orcamento=budget,estados_viaveis=len(states),estados_k_max=len(fixed),escolas_otimas=maxk,
        matriculas_otimas=best,matriculas_guloso=int(enr[greedy]),
        ganho_potencial_matriculas=int(best-enr[greedy]),
        tempo_flip_vazio=flip,tempo_troca_livre_guloso=swap,
        prob_otimo_troca_melhoria=reach[greedy],
        otimos_locais_subotimos=len(traps),
        guloso_otimo=greedy in target)

def main():
    df = pd.read_csv(
        DATA / "cenario_misto_climatizacao_2025.csv",
        dtype={"codigo_escola": str}
    ).sort_values("codigo_escola").reset_index(drop=True)

    rows=[]
    for n in (8,10,12):
        for rep in range(10):
            d,b=sample_instance(df,n,rep)
            r=calc(d,b);r['rep']=rep+1;rows.append(r)
            print(f'n={n} rep={rep+1} viable={r["estados_viaveis"]} flip={r["tempo_flip_vazio"]:.1f} swap={r["tempo_troca_livre_guloso"]:.1f} reach={r["prob_otimo_troca_melhoria"]:.3f}',flush=True)
    out=pd.DataFrame(rows)
    out.to_csv(
        RESULTS / "resultados_30_instancias_markov.csv",
        index=False
    )
    summary=out.groupby('n').agg(instancias=('rep','count'),mediana_flip=('tempo_flip_vazio','median'),
        mediana_troca_livre=('tempo_troca_livre_guloso','median'),
        guloso_ja_otimo=('guloso_otimo','sum'),
        prob_media_sucesso_melhoria=('prob_otimo_troca_melhoria','mean'),
        casos_com_otimos_locais=('otimos_locais_subotimos',lambda a:int((a>0).sum())),
        media_otimos_locais=('otimos_locais_subotimos','mean')).reset_index()
    summary.to_csv(
        RESULTS / "resumo_30_instancias_markov.csv",
        index=False
    )
    print('\nRESUMO\n',summary.to_string(index=False),flush=True)
    print('TOTAL',len(out),'melhoria garantida',sum(out.prob_otimo_troca_melhoria>=1-1e-10),'com armadilhas',sum(out.otimos_locais_subotimos>0),'guloso otimo',out.guloso_otimo.sum(),flush=True)
if __name__=='__main__':main()
