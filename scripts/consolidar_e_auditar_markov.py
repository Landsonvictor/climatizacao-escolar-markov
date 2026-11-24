"""Consolida resultados existentes e corrige comparações não pareadas.
Uso: python consolidar_e_auditar_markov.py
Sem conexão ou modificação ao PostgreSQL.
"""
from pathlib import Path
import pandas as pd, numpy as np
from scipy.stats import binomtest, wilcoxon
from comparar_operadores_swap_markov import instance,kernel,expected_time
from testar_regra_mobilidade import sample_new
R=Path(__file__).resolve().parent.parent
D=pd.read_csv(R/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
new=pd.read_csv(R/'results'/'resultados_regra_mobilidade.csv')
new=new[new.conjunto=='novo_teste'].copy()
assert len(new)==30 and new.limiar.nunique()==1 and np.isclose(new.limiar.iloc[0],.2)
rows=[]
for n in (8,10,12):
  for rep in range(10):
    sub,b=sample_new(D,n,rep)
    _,k,states,target,start=instance(sub,b)
    p1=kernel(states,n,k,1);p2=kernel(states,n,k,2)
    m=sub.matriculas.to_numpy(int)
    val={s:sum(int(m[i]) for i in range(n) if s>>i&1) for s in states}
    is_stuck={s:(s not in target and not any(t!=s and val[t]>val[s] and p>0 for t,p in p1[s].items())) for s in states}
    old={s:p2[s] if is_stuck[s] else p1[s] for s in states}
    t_old=expected_time(states,target,start,old)
    r=new[(new.n==n)&(new.caso==rep+1)].iloc[0]
    t_base=expected_time(states,target,start,p1)
    assert np.isclose(t_base,r.tempo_1swap,rtol=1e-8,atol=1e-8)
    t_new=float(r.tempo_regra)
    rows.append(dict(n=n,caso=rep+1,orcamento=b,estados=len(states),tempo_1swap=t_base,tempo_adaptativo_antigo=t_old,tempo_regra_mobilidade=t_new,delta_regra_vs_antigo=t_new-t_old,delta_regra_vs_baseline=t_new-t_base))
out=pd.DataFrame(rows)
out.to_csv(R/'results'/'comparacao_pareada_corrigida.csv',index=False)

def stat(col):
 a=out[col].to_numpy(float)
 dif=a[np.abs(a)>1e-7]
 better=int((dif<0).sum()); worse=int((dif>0).sum()); tie=len(a)-len(dif)
 p=float(binomtest(better,len(dif),.5).pvalue) if len(dif) else 1.0
 return dict(melhorias=better,pioras=worse,empates=tie,media_delta_tentativas=float(a.mean()),mediana_delta_tentativas=float(np.median(a)),teste_sinais_p=p)
summary=pd.DataFrame([dict(comparacao='Regra mobilidade vs adaptativo anterior',**stat('delta_regra_vs_antigo')),dict(comparacao='Regra mobilidade vs 1-swap',**stat('delta_regra_vs_baseline'))])
summary.to_csv(R/'results'/'resumo_comparacao_pareada_corrigida.csv',index=False)
print(summary.to_string(index=False));print('n=',len(out),'mean times',out[['tempo_1swap','tempo_adaptativo_antigo','tempo_regra_mobilidade']].mean().to_dict())
