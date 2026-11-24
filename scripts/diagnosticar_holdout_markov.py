"""Diagnostico reproduzivel da validacao independente; nao altera CSV originais.
Executar na pasta: python diagnosticar_holdout_markov.py
Requer cenario_misto_climatizacao_2025.csv e scripts anteriores.
"""
from pathlib import Path
import numpy as np, pandas as pd
from collections import defaultdict
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from comparar_operadores_swap_markov import instance, kernel
from validacao_independente_markov import sample_holdout
P=Path(__file__).resolve().parent.parent

def hitting_vector(states,target,trans):
    non=[s for s in states if s not in target]
    idx={s:i for i,s in enumerate(non)}
    r=[];c=[];v=[]
    for s in non:
        for t,p in trans[s].items():
            if t in idx and p:
                r.append(idx[s]);c.append(idx[t]);v.append(p)
    q=coo_matrix((v,(r,c)),shape=(len(non),len(non))).tocsr()
    z=spsolve(eye(len(non),format='csr')-q,np.ones(len(non))) if non else np.array([])
    return {**{s:float(z[idx[s]]) for s in non},**{s:0. for s in target}},idx,q

def main():
    df=pd.read_csv(P/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    overall=[];details=[]
    for n in (8,10,12):
      for rep in range(10):
        sub,b=sample_holdout(df,n,rep)
        _,k,states,target,start=instance(sub,b)
        p1=kernel(states,n,k,1);p2=kernel(states,n,k,2)
        matr=sub.matriculas.to_numpy(int)
        vals={s:sum(int(matr[i]) for i in range(n) if s>>i&1) for s in states}
        triggers={s for s in states if s not in target and not any(t!=s and vals[t]>vals[s] and pr>0 for t,pr in p1[s].items())}
        adaptive={s:(p2[s] if s in triggers else p1[s]) for s in states}
        t1,_,_=hitting_vector(states,target,p1)
        ta,idx,q=hitting_vector(states,target,adaptive)
        if start in target:continue
        d=t1[start]-ta[start]
        if abs(d)<1e-7:continue
        # visits under adaptive chain from the common greedy start
        # solution of (I-Q_A)^T v=e_start
        nn=[s for s in states if s not in target]
        ix={s:i for i,s in enumerate(nn)}
        rr=[];cc=[];vv=[]
        for s in nn:
          for t,p in adaptive[s].items():
            if t in ix and p:
              rr.append(ix[s]);cc.append(ix[t]);vv.append(p)
        qa=coo_matrix((vv,(rr,cc)),shape=(len(nn),len(nn))).tocsr()
        rhs=np.zeros(len(nn));rhs[ix[start]]=1.
        visits=spsolve(eye(len(nn),format='csr')-qa.T,rhs)
        sum_contrib=0
        for s in sorted(triggers):
          effect=sum((p2[s].get(t,0)-p1[s].get(t,0))*t1[t] for t in set(p1[s])|set(p2[s]))
          contribution=visits[ix[s]]*effect
          sum_contrib+=contribution
          better2=sum(pr for t,pr in p2[s].items() if t!=s and vals[t]>vals[s])
          worse2=sum(pr for t,pr in p2[s].items() if t!=s and vals[t]<vals[s])
          better1=sum(pr for t,pr in p1[s].items() if t!=s and vals[t]>vals[s])
          details.append(dict(n=n,caso=rep+1,estado=s,eh_inicial=s==start,matriculas_estado=vals[s],melhor_otimo=max(vals[t] for t in target),folga_reais=b-sum(int(sub.custo_misto_estimado.iloc[i]) for i in range(n) if s>>i&1),visitas_esperadas=visits[ix[s]],prob_melhorar_1swap=better1,prob_melhorar_2swap=better2,prob_piorar_2swap=worse2,efeito_local_sobre_tempo_baseline=effect,contribuicao_delta_t_adapt_menos_base=contribution))
        assert abs(sum_contrib-(ta[start]-t1[start]))<1e-7,(n,rep,sum_contrib,ta[start]-t1[start])
        overall.append(dict(n=n,caso=rep+1,orcamento=b,estados_k=len(states),estados_disparo=len(triggers),tempo_1swap=t1[start],tempo_adaptativo=ta[start],ganho_pct=(t1[start]-ta[start])/t1[start]*100,delta_tempo=ta[start]-t1[start],soma_contribuicoes=sum_contrib,efeitos_locais_favoraveis=sum(1 for x in details if x['n']==n and x['caso']==rep+1 and x['efeito_local_sobre_tempo_baseline']<0),efeitos_locais_desfavoraveis=sum(1 for x in details if x['n']==n and x['caso']==rep+1 and x['efeito_local_sobre_tempo_baseline']>0)))
    results=pd.DataFrame(overall); states=pd.DataFrame(details)
    results.to_csv(P/'results'/'diagnostico_independente_sete_casos.csv',index=False)
    states.to_csv(P/'results'/'contribuicoes_independentes_por_estado.csv',index=False)
    print(results.round(3).to_string(index=False));print('\nESTADOS:\n',states.round(3).to_string(index=False));print('Arquivos gravados')
if __name__=='__main__':main()
