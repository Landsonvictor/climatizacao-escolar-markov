"""Analisa otimos locais de troca 1-por-1 e escape via troca 2-por-2.
Somente arquivos CSV locais; nao altera o PostgreSQL.
Executar: python analisar_armadilhas_2swap.py
"""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from comparar_30_instancias_markov import sample_instance
ROOT=Path(__file__).resolve().parent.parent

def run():
    df=pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    rows=[];inst=[]
    for n in (8,10,12):
      for rep in range(10):
        sub,B=sample_instance(df,n,rep)
        cost=sub.custo_misto_estimado.to_numpy(dtype=np.int64); enr=sub.matriculas.to_numpy(dtype=np.int64)
        masks=np.arange(1<<n,dtype=np.int32)
        c=np.zeros(1<<n,dtype=np.int64);m=np.zeros_like(c);k=np.zeros(1<<n,dtype=np.int16)
        for i in range(n):
          on=(masks&(1<<i))!=0
          c+=on*cost[i];m+=on*enr[i];k+=on
        viable=[int(x) for x in masks[c<=B]]
        kmax=max(k[s] for s in viable)
        fixed=[s for s in viable if k[s]==kmax]; fset=set(fixed)
        best=max(m[s] for s in fixed)
        target={s for s in fixed if m[s]==best}
        order=sorted(range(n),key=lambda i:(cost[i],-enr[i],str(sub.codigo_escola.iloc[i])))
        greedy=0;spent=0
        for i in order:
          if spent+cost[i]<=B:greedy|=1<<i;spent+=int(cost[i])
        traps=[];escapes=0;trap_needing_nonimprove=0
        for s in fixed:
          sel=[i for i in range(n) if s>>i&1];non=[i for i in range(n) if not(s>>i&1)]
          one=[s^(1<<i)^(1<<j) for i in sel for j in non if (s^(1<<i)^(1<<j)) in fset]
          goodone=[t for t in one if m[t]>m[s]]
          if s in target or goodone:continue
          traps.append(s)
          twos=[s^(1<<i)^(1<<j)^(1<<a)^(1<<b) for i,j in combinations(sel,2) for a,b in combinations(non,2)]
          valid2=[t for t in twos if t in fset]
          good2=[t for t in valid2 if m[t]>m[s]]
          # Look for a sequence of two swaps with an intermediary that is not an improvement
          bridge=[(v,w) for v in one if m[v]<=m[s] for w in (v^(1<<i)^(1<<j) for i in range(n) if v>>i&1 for j in range(n) if not(v>>j&1)) if w in fset and m[w]>m[s]]
          escapes+=bool(good2)
          trap_needing_nonimprove+=bool(bridge)
          rows.append(dict(n=n,rep=rep+1,estado=int(s),codigo_selecionadas=';'.join(sub.codigo_escola.iloc[i] for i in sel),orcamento=B,escolas_concluidas=int(kmax),matriculas_estado=int(m[s]),matriculas_otimas=int(best),lacuna_matriculas=int(best-m[s]),custo_estado=int(c[s]),folga_orcamentaria=int(B-c[s]),vizinhos_1swap_viaveis=len(one),vizinhos_2swap_viaveis=len(valid2),melhor_2swap=max([int(m[t]-m[s]) for t in good2],default=0),quantidade_2swaps_melhoram=len(good2),possui_escape_2swap_direto=bool(good2),possui_escape_2_passos_nao_monotonico=bool(bridge)))
        inst.append(dict(n=n,rep=rep+1,orcamento=B,otimos_locais_subotimos=len(traps),armadilhas_com_escape_2swap=sum(r['possui_escape_2swap_direto'] for r in rows if r['n']==n and r['rep']==rep+1),matriculas_guloso=int(m[greedy]),matriculas_otimas=int(best)))
    pd.DataFrame(rows).to_csv(ROOT/'results'/'armadilhas_1swap_2swap.csv',index=False)
    pd.DataFrame(inst).to_csv(ROOT/'results'/'resumo_armadilhas_por_instancia.csv',index=False)
    print('Instancias:',len(inst),'com armadilhas:',sum(x['otimos_locais_subotimos']>0 for x in inst))
    print('Total armadilhas:',len(rows),'com fuga direta 2swap:',sum(x['possui_escape_2swap_direto'] for x in rows),'fuga 2 passos nao monotonicos:',sum(x['possui_escape_2_passos_nao_monotonico'] for x in rows))
    print(pd.DataFrame(rows)[['n','rep','lacuna_matriculas','folga_orcamentaria','vizinhos_1swap_viaveis','quantidade_2swaps_melhoram','melhor_2swap']].to_string(index=False))
if __name__=='__main__':run()
