from pathlib import Path
import numpy as np,pandas as pd
from testar_regra_mobilidade import sample_new
from comparar_operadores_swap_markov import instance,kernel,expected_time
root=Path(__file__).resolve().parent.parent;df=pd.read_csv(root/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
rows=[]
for n in (8,10,12):
 for rep in range(10):
  sub,b=sample_new(df,n,rep); _,k,states,target,start=instance(sub,b)
  p1=kernel(states,n,k,1);p2=kernel(states,n,k,2);m=sub.matriculas.to_numpy(int)
  value={s:sum(int(m[i]) for i in range(n) if s>>i&1) for s in states}
  t1=expected_time(states,target,start,p1)
  rule={s:(p2[s] if s not in target and not any(t!=s and value[t]>value[s] and p>0 for t,p in p1[s].items()) else p1[s]) for s in states}
  old=expected_time(states,target,start,rule)
  rows.append(dict(n=n,rep=rep+1,t1=t1,t_adapt_antigo=old))
r=pd.DataFrame(rows);new=pd.read_csv(root/'results'/'resultados_regra_mobilidade.csv').query("conjunto=='novo_teste'")
r=r.merge(new[['n','caso','tempo_regra']],left_on=['n','rep'],right_on=['n','caso'])
r['ganho_novo_vs_antigo_pct']=np.where(r.t_adapt_antigo>1e-8,100*(r.t_adapt_antigo-r.tempo_regra)/r.t_adapt_antigo,0.)
print('new vs old better/worse/tie',sum(r.ganho_novo_vs_antigo_pct>1e-6),sum(r.ganho_novo_vs_antigo_pct< -1e-6),sum(abs(r.ganho_novo_vs_antigo_pct)<=1e-6))
print(r.loc[abs(r.ganho_novo_vs_antigo_pct)>1e-6].to_string(index=False))
r.to_csv(root/'results'/'comparacao_regra_nova_vs_adaptativo.csv',index=False)
