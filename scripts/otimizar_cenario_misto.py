"""Otimização lexicográfica de escolas; usa somente CSV, sem alterar o banco.
Uso: python otimizar_cenario_misto.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint

ROOT=Path(__file__).parent.parent
D=pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv', dtype={'codigo_escola':str})
assert len(D)==272 and D.codigo_escola.is_unique
assert ((D.salas_simples_simuladas+D.salas_intermediarias_simuladas+D.salas_complexas_simuladas)==D.deficit_salas).all()
assert (D.custo_misto_estimado==9000*D.salas_simples_simuladas+15000*D.salas_intermediarias_simuladas+25000*D.salas_complexas_simuladas).all()
costs=D.custo_misto_estimado.to_numpy(dtype=float)/1000
students=D.matriculas.to_numpy(dtype=float)
N=len(D)
budgets=[6142500,12285000,18427500]
output=[]; selections=[]
for B in budgets:
    # First maximize number of schools. Sort smallest costs to determine k exactly.
    k=int(np.searchsorted(np.cumsum(np.sort(costs)),B/1000,side='right'))
    # Then maximize matriculas subject to exact k schools and budget.
    res=milp(c=-students,integrality=np.ones(N),bounds=Bounds(np.zeros(N),np.ones(N)),
             constraints=[LinearConstraint(costs, -np.inf, B/1000),LinearConstraint(np.ones(N),k,k)],
             options={'time_limit':60,'mip_rel_gap':0.0})
    print('Budget:',B,'k',k,'status',res.status,'msg',res.message,'gap',getattr(res,'mip_gap',None),flush=True)
    if res.x is not None:
        chosen=np.rint(res.x).astype(int)
        count=int(chosen.sum()); spent=int(np.dot(chosen,costs)*1000); mat=int(np.dot(chosen,students))
        assert count==k and spent<=B
        print('escolas',count,'matriculas',mat,'gasto',spent,'sobra',B-spent,flush=True)
        output.append({'orcamento_reais':B,'escolas_otimas':k,'matriculas_abrangidas':mat,'gasto_reais':spent,'saldo_reais':B-spent,'status_solver':res.status,'gap_solver':getattr(res,'mip_gap',None)})
        selected=D.loc[chosen==1,['codigo_escola','nome_escola','deficit_salas','matriculas','custo_misto_estimado']].copy()
        selected.insert(0,'orcamento_reais',B)
        selections.append(selected)
    else:
        output.append({'orcamento_reais':B,'escolas_otimas':k,'matriculas_abrangidas':None,'status_solver':res.status})
pd.DataFrame(output).to_csv(ROOT/'results'/'resultados_otimizacao_cenario_misto.csv',index=False,encoding='utf-8-sig')
if selections: pd.concat(selections,ignore_index=True).to_csv(ROOT/'results'/'escolas_selecionadas_cenario_misto.csv',index=False,encoding='utf-8-sig')
