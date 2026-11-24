"""Diagnostico exploratorio de indicadores locais nas instancias de desenvolvimento e validacao.
Nao seleciona nem ajusta nova regra a partir do holdout. Executar na pasta contendo scripts anteriores.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from comparar_operadores_swap_markov import instance,kernel,expected_time
from comparar_30_instancias_markov import sample_instance
from validacao_independente_markov import sample_holdout

ROOT=Path(__file__).resolve().parent.parent

def main():
 df=pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
 rows=[]
 for group,sampler in [('desenvolvimento',sample_instance),('validacao',sample_holdout)]:
  for n in (8,10,12):
   for rep in range(10):
    sub,b=sampler(df,n,rep)
    _,k,states,target,start=instance(sub,b)
    p1=kernel(states,n,k,1);p2=kernel(states,n,k,2)
    m=sub.matriculas.to_numpy(int);c=sub.custo_misto_estimado.to_numpy(int)
    values={s:int(sum(m[i] for i in range(n) if (s>>i)&1)) for s in states}
    triggered=[s for s in states if s not in target and not any(t!=s and values[t]>values[s] and prob>0 for t,prob in p1[s].items())]
    adap={s:(p2[s] if s in triggered else p1[s]) for s in states}
    t1=expected_time(states,target,start,p1);ta=expected_time(states,target,start,adap)
    change=(t1-ta)/t1*100 if t1>1e-8 else 0.
    for s in triggered:
     entries={}
     for name,p in [('swap1',p1[s]),('swap2',p2[s])]:
      entries['p_mov_'+name]=sum(prob for t,prob in p.items() if t!=s)
      entries['p_melhora_'+name]=sum(prob for t,prob in p.items() if t!=s and values[t]>values[s])
      entries['p_piora_'+name]=sum(prob for t,prob in p.items() if t!=s and values[t]<values[s])
      entries['delta_matriculas_'+name]=sum(prob*(values[t]-values[s]) for t,prob in p.items())
     spent=sum(int(c[i]) for i in range(n) if (s>>i)&1)
     rows.append(dict(conjunto=group,n=n,caso=rep+1,estado=s,estado_inicial=s==start,orcamento=b,folga=b-spent,folga_pct=100*(b-spent)/b,estados_viaveis=len(states),estados_disparo=len(triggered),matriculas=values[s],tempo_1swap=t1,tempo_adaptativo=ta,ganho_pct=change,resultado='melhora' if change>1e-7 else ('piora' if change < -1e-7 else 'empate'),**entries))
  print('Concluido',group,flush=True)
 out=pd.DataFrame(rows)
 out.to_csv(ROOT/'results'/'indicadores_locais_swap_60_instancias.csv',index=False)
 sel=out[(out.conjunto=='validacao')&(out.resultado!='empate')].copy()
 cols=['folga_pct','p_mov_swap1','p_mov_swap2','p_melhora_swap2','p_piora_swap2','delta_matriculas_swap1','delta_matriculas_swap2']
 summary=sel.groupby('resultado')[cols].agg(['min','median','max']).round(5)
 summary.to_csv(ROOT/'results'/'resumo_indicadores_validacao.csv')
 print('\nEstados de ativacao',len(out),'na validacao',sum(out.conjunto=='validacao'))
 print('\nCASOS VALIDAÇÃO COM ALTERAÇÃO\n',sel[['n','caso','resultado','ganho_pct']+cols].round(4).to_string(index=False))
 print('\nRESUMO\n',summary.to_string())
 return out
if __name__=='__main__':main()
