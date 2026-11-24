"""Analise descritiva reprodutivel das 30 instancias; nenhuma alteracao no PostgreSQL."""
from pathlib import Path
import numpy as np
import pandas as pd
from comparar_30_instancias_markov import sample_instance
from comparar_operadores_swap_markov import instance, kernel
ROOT=Path(__file__).resolve().parent.parent

def main():
    base=pd.read_csv(ROOT/'data'/'cenario_misto_climatizacao_2025.csv',dtype={'codigo_escola':str}).sort_values('codigo_escola').reset_index(drop=True)
    r=pd.read_csv(ROOT/'results'/'resultados_swap_adaptativo_30_instancias.csv')
    r=r[np.isclose(r.beta,1.0)].copy()
    out=[]
    for n in (8,10,12):
        for rep in range(10):
            sub,b=sample_instance(base,n,rep)
            _,k,states,target,start=instance(sub,b)
            costs=sub.custo_misto_estimado.to_numpy(int)
            mats=sub.matriculas.to_numpy(int)
            def c(s):return sum(int(costs[i]) for i in range(n) if s>>i&1)
            def v(s):return sum(int(mats[i]) for i in range(n) if s>>i&1)
            one=kernel(states,n,k,1);two=kernel(states,n,k,2)
            valid1={s:[z for z,p in one[s].items() if z!=s and p>0] for s in states}
            valid2={s:[z for z,p in two[s].items() if z!=s and p>0] for s in states}
            imp1={s:[z for z in valid1[s] if v(z)>v(s)] for s in states}
            imp2={s:[z for z in valid2[s] if v(z)>v(s)] for s in states}
            traps=[s for s in states if s not in target and not imp1[s]]
            rescue=[s for s in traps if imp2[s]]
            rec=r[(r.n==n)&(r.rep==rep+1)].iloc[0]
            out.append(dict(n=n,rep=rep+1,orcamento=b,estados_k=len(states),k=k,
                inicio_otimo=start in target,folga_inicial=b-c(start),folga_relativa=(b-c(start))/b,
                matriculas_iniciais=v(start),matriculas_otimas=max(v(s) for s in target),gap_inicial=max(v(s) for s in target)-v(start),
                vizinhos_1swap_inicial=len(valid1[start]),vizinhos_2swap_inicial=len(valid2[start]),
                melhorias_1swap_inicial=len(imp1[start]),melhorias_2swap_inicial=len(imp2[start]),
                taxa_1swap_viavel_media=np.mean([len(valid1[s])/(k*(n-k)) if k*(n-k)>0 else 0 for s in states]),
                otimos_locais_subotimos=len(traps),otimos_locais_resgataveis_2swap=len(rescue),
                tempo_1swap=rec.tempo_1swap,tempo_adaptativo=rec.tempo_adaptativo,
                ganho_pct=rec.melhoria_pct,ganhou=bool(rec.tempo_adaptativo<rec.tempo_1swap-1e-7)))
    df=pd.DataFrame(out)
    df.to_csv(ROOT/'results'/'diagnostico_estrutural_30_instancias.csv',index=False)
    s=df.groupby('ganhou').agg(instancias=('n','count'),mediana_folga_relativa=('folga_relativa','median'),
        mediana_estados=('estados_k','median'),mediana_gap_matriculas=('gap_inicial','median'),
        mediana_vizinhos_viaveis=('vizinhos_1swap_inicial','median'),
        mediana_taxa_1swap_viavel=('taxa_1swap_viavel_media','median'),
        casos_com_armadilhas=('otimos_locais_subotimos',lambda x:int((x>0).sum())),
        total_armadilhas=('otimos_locais_subotimos','sum'),inicio_ja_otimo=('inicio_otimo','sum')).reset_index()
    s.to_csv(ROOT/'results'/'resumo_diagnostico_estrutural.csv',index=False)
    print('RESUMO:\n',s.to_string(index=False))
    print('\nBENEFICIADAS:\n',df[df.ganhou][['n','rep','folga_relativa','estados_k','gap_inicial','otimos_locais_subotimos','otimos_locais_resgataveis_2swap','ganho_pct']].to_string(index=False))
    print('\nARMADILHAS FORA DOS BENEFICIADOS:\n',df[(~df.ganhou)&(df.otimos_locais_subotimos>0)][['n','rep','otimos_locais_subotimos']].to_string(index=False))
    print('\nCORRELACOES (nao causal):')
    for field in ['folga_relativa','estados_k','gap_inicial','taxa_1swap_viavel_media','otimos_locais_subotimos']:
        print(field,df[[field,'ganho_pct']].corr(method='spearman').iloc[0,1])
if __name__=='__main__':main()
