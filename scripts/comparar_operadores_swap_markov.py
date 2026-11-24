"""Experimento reproduzivel de 1-swap, 2-swap e hibrido 50/50.
Estados: subconjuntos viaveis com cardinalidade maxima k. Ponto inicial: guloso por custo.
Cada passo: probabilidade 1/2 de espera; caso contrario sorteio uniforme entre pares possiveis;
proposta orcamentariamente inviavel resulta em espera. Otimo lexicografico: (k, matriculas).
Tempo = hitting time exato por sistema linear; infinito se existir classe alcancavel que nao chega ao alvo.
Uso: python comparar_operadores_swap_markov.py
"""
from pathlib import Path
from itertools import combinations
from collections import defaultdict, deque
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from comparar_30_instancias_markov import sample_instance
ROOT=Path(__file__).resolve().parent.parent

def instance(sub, budget):
    n=len(sub); costs=sub.custo_misto_estimado.to_numpy(int); mats=sub.matriculas.to_numpy(int)
    allmask=np.arange(1<<n,dtype=np.int64)
    c=np.zeros(1<<n,dtype=np.int64);m=c.copy();k=np.zeros(1<<n,dtype=int)
    for i in range(n):
        yes=(allmask&(1<<i))!=0
        c+=yes*costs[i];m+=yes*mats[i];k+=yes
    viable=[int(s) for s in allmask[c<=budget]]
    maxk=int(max(k[s] for s in viable))
    states=[s for s in viable if k[s]==maxk]
    best=max(m[s] for s in states)
    target={s for s in states if m[s]==best}
    order=sorted(range(n), key=lambda i:(costs[i],-mats[i],str(sub.codigo_escola.iloc[i])))
    start=0;spent=0
    for i in order:
        if spent+costs[i]<=budget:start|=1<<i;spent+=int(costs[i])
    assert k[start]==maxk
    return n,maxk,states,target,start

def kernel(states,n,k,swap_size):
    st=set(states)
    result={}
    for s in states:
        selected=[i for i in range(n) if s>>i&1]
        absent=[i for i in range(n) if not(s>>i&1)]
        selsets=list(combinations(selected,swap_size))
        addsets=list(combinations(absent,swap_size))
        if not selsets or not addsets:
            result[s]={s:1.0};continue
        weight=0.5/(len(selsets)*len(addsets))
        probs=defaultdict(float);probs[s]=0.5
        for rem in selsets:
            rm=sum(1<<i for i in rem)
            for add in addsets:
                am=sum(1<<j for j in add)
                d=s^rm^am
                probs[d if d in st else s]+=weight
        result[s]=dict(probs)
    return result

def expected_time(states,target,start,trans):
    if start in target:return 0.0
    # Reverse reachability: every reachable state from start must be able to hit target
    nbr={s:{t for t,p in trans[s].items() if p>0 and t!=s} for s in states}
    reached={start};stack=[start]
    while stack:
        for v in nbr[stack.pop()]:
            if v not in reached:reached.add(v);stack.append(v)
    rev=defaultdict(set)
    for s,ns in nbr.items():
        for t in ns:rev[t].add(s)
    co=set(target);stack=list(target)
    while stack:
        for v in rev[stack.pop()]:
            if v not in co:co.add(v);stack.append(v)
    if not reached.issubset(co):return float('inf')
    non=[s for s in reached if s not in target]
    ix={s:i for i,s in enumerate(non)}
    rr=[];cc=[];vv=[]
    for s in non:
        for t,p in trans[s].items():
            if t in ix:rr.append(ix[s]);cc.append(ix[t]);vv.append(p)
    q=coo_matrix((vv,(rr,cc)),shape=(len(non),len(non))).tocsr()
    ans=spsolve(eye(len(non),format='csr')-q,np.ones(len(non)))
    return float(ans[ix[start]])

def main():
    df=pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv', dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    rows=[]
    for n in (8,10,12):
        for rep in range(10):
            sub,b=sample_instance(df,n,rep)
            _,k,states,target,start=instance(sub,b)
            t1=kernel(states,n,k,1)
            t2=kernel(states,n,k,2)
            hybrid={s:{dst:0.5*t1[s].get(dst,0)+0.5*t2[s].get(dst,0) for dst in set(t1[s])|set(t2[s])} for s in states}
            t_1=expected_time(states,target,start,t1)
            t_2=expected_time(states,target,start,t2)
            t_h=expected_time(states,target,start,hybrid)
            rows.append({'n':n,'rep':rep+1,'orcamento':b,'k':k,'estados_k':len(states),'otimo_inicial':start in target,'tempo_1swap':t_1,'tempo_2swap':t_2,'tempo_hibrido':t_h,'melhor_operador':('inicial_otimo' if start in target else min([(t_1,'1swap'),(t_2,'2swap'),(t_h,'hibrido')])[1])})
            print(n,rep+1,'states',len(states),'times',round(t_1,2),round(t_2,2),round(t_h,2),flush=True)
    out=pd.DataFrame(rows)
    out.to_csv(ROOT/'results'/'resultados_comparacao_operadores_swap.csv',index=False)
    summary=[]
    for n,g in out.groupby('n'):
        vals={'n':n,'instancias':len(g),'inicio_ja_otimo':int(g.otimo_inicial.sum()),'casos_2swap_infinito':int(np.isinf(g.tempo_2swap).sum()),'mediana_1swap':float(g.tempo_1swap.median()),'mediana_2swap_finita':float(g.tempo_2swap.replace(np.inf,np.nan).median()),'mediana_hibrido':float(g.tempo_hibrido.median()),'hibrido_melhor_1swap':int((g.tempo_hibrido<g.tempo_1swap-1e-6).sum()),'hibrido_pior_1swap':int((g.tempo_hibrido>g.tempo_1swap+1e-6).sum())}
        summary.append(vals)
    summ=pd.DataFrame(summary)
    summ.to_csv(ROOT/'results'/'resumo_comparacao_operadores_swap.csv',index=False)
    print('\n',summ.to_string(index=False))
if __name__=='__main__':main()
