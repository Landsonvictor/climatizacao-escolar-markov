"""Verifica ergodicidade e absorcao do 1-swap e do hibrido 50/50.

Executar na mesma pasta dos scripts historicos e do CSV de entrada.
Otimiza em espaco finito de subconjuntos viaveis de cardinalidade maxima k.
Uma tentativa de transicao inclui espera explicita e propostas inviaveis.
Nao altera qualquer dado anterior, gera arquivos com prefixo auditoria_absorcao_.
"""
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, eye
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from comparar_30_instancias_markov import sample_instance
from comparar_operadores_swap_markov import instance, kernel, expected_time

ROOT = Path(__file__).resolve().parent.parent
TOL = 1e-8


def analise_cadeia(states, target, start, transition):
    ids = {s: i for i, s in enumerate(states)}
    size = len(states)
    rr, cc, vv = [], [], []
    for s, outs in transition.items():
        assert abs(sum(outs.values()) - 1.0) < 1e-10, ('nao estocastica', s)
        assert all(p >= 0 for p in outs.values()), ('prob negativa', s)
        for d, p in outs.items():
            if p > 0:
                rr.append(ids[s]); cc.append(ids[d]); vv.append(p)
    mat = coo_matrix((vv, (rr, cc)), shape=(size, size)).tocsr()
    components, _ = connected_components(mat, directed=True, connection='strong')
    irreducible = components == 1
    # Cada estado tem self-loop >= 1/2 nos kernels usados; se irreducivel, aperiódica.
    diagonal_min = float(mat.diagonal().min())
    aperiodic = irreducible and diagonal_min > 0

    non = [s for s in states if s not in target]
    absorbing = sorted(target)
    ix = {s: i for i, s in enumerate(non)}
    jx = {s: i for i, s in enumerate(absorbing)}
    qrows = []; qcols = []; qvals = []
    rrows = []; rcols = []; rvals = []
    for s in non:
        for d, p in transition[s].items():
            if d in ix:
                qrows.append(ix[s]); qcols.append(ix[d]); qvals.append(p)
            else:
                rrows.append(ix[s]); rcols.append(jx[d]); rvals.append(p)
    Q = coo_matrix((qvals,(qrows,qcols)), shape=(len(non),len(non))).tocsc()
    R = coo_matrix((rvals,(rrows,rcols)), shape=(len(non),len(absorbing))).tocsr()
    if start in target:
        t = 0.; prob = 1.; distribution = {s: float(s == start) for s in absorbing}
        finite = True
    elif not irreducible:
        # A auditoria atual so soluciona explicitamente cadeias comprovadamente irreduciveis.
        t = float('nan'); prob = float('nan'); distribution = {}
        finite = False
    else:
        factor = splu(eye(len(non), format='csc') - Q)
        duration = factor.solve(np.ones(len(non)))
        # Matriz completa de probabilidades por estado transitorio e otimo.
        B = factor.solve(R.toarray())
        assert np.allclose(B.sum(axis=1),1.,atol=1e-7), 'algum estado transitorio nao absorve com probabilidade um'
        assert np.min(B) >= -TOL, 'B contem probabilidade negativa'
        row = np.asarray(B[ix[start],:]).reshape(-1)
        t = float(duration[ix[start]])
        prob = float(row.sum())
        distribution = {s: float(v) for s,v in zip(absorbing,row)}
        finite = np.isfinite(t)
        assert np.isclose(prob,1.,atol=1e-7), ('absorçao falhou',prob)
        assert all(p >= -TOL for p in row), ('probabilidade negativa',row)
    return {
        'n_estados':size,'n_otimos':len(target),'n_classes_fortemente_conexas':components,
        'irreducivel':bool(irreducible),'aperiodica':bool(aperiodic),
        'min_autotransicao':diagonal_min,'tempo_absorcao':t,'prob_absorcao_total':prob,
        'tempo_finito':bool(finite),'distribuicao_otimos':distribution,
    }


def main():
    df = pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    output=[]
    for n in (8,10,12):
        for rep in range(10):
            sub,budget=sample_instance(df,n,rep)
            _,k,states,target,start=instance(sub,budget)
            p1=kernel(states,n,k,1)
            p2=kernel(states,n,k,2)
            ph={s:{d:0.5*p1[s].get(d,0)+0.5*p2[s].get(d,0) for d in p1[s].keys()|p2[s].keys()} for s in states}
            for name,trans in [('1swap',p1),('hibrido_50_50',ph)]:
                out=analise_cadeia(states,target,start,trans)
                original=expected_time(states,target,start,trans)
                assert np.isclose(original,out['tempo_absorcao'],rtol=1e-7,atol=1e-7), ('tempos diferentes',n,rep,name,original,out['tempo_absorcao'])
                output.append(dict(n=n,rep=rep+1,orcamento=budget,k=k,operador=name,estado_inicial_otimo=(start in target),**{a:v for a,v in out.items() if a!='distribuicao_otimos'},tempo_primeira_chegada=original))
        print('Concluidas as 10 instancias de n =',n,flush=True)
    result=pd.DataFrame(output)
    result.to_csv(ROOT/'results'/'auditoria_absorcao_60_casos.csv',index=False)
    summary=result.groupby(['n','operador']).agg(casos=('rep','count'),todos_irredutiveis=('irreducivel','all'),todos_aperiodicos=('aperiodica','all'),menor_prob_absorcao=('prob_absorcao_total','min'),mediana_tempo=('tempo_absorcao','median'),maior_erro_tempos=('tempo_absorcao',lambda x:float(np.max(np.abs(x.to_numpy()-result.loc[x.index,'tempo_primeira_chegada'].to_numpy()))))).reset_index()
    summary.to_csv(ROOT/'results'/'auditoria_absorcao_resumo.csv',index=False)
    print(summary.to_string(index=False),flush=True)

if __name__=='__main__':main()
