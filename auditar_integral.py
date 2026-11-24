"""Executa toda a sequência em uma cópia do projeto e compara com referências de 07/11."""
from pathlib import Path
import os, subprocess, sys, tempfile, shutil
import pandas as pd
ROOT=Path(__file__).resolve().parent
steps=['verificar_projeto.py','gerar_cenario_misto_climatizacao.py data/escolas_custos_uniformes_2025.tsv cenario_misto_climatizacao_2025.csv','otimizar_cenario_misto.py','experimento_markov_climatizacao.py','varredura_alpha_markov.py','experimento_duas_fases_markov.py','comparar_30_instancias_markov.py','analisar_armadilhas_2swap.py','comparar_operadores_swap_markov.py','testar_swap_adaptativo_markov.py','analisar_estrutura_adaptativo.py','analisar_escape_armadilhas_markov.py','decompor_ganho_adaptativo_markov.py','validacao_independente_markov.py','diagnosticar_holdout_markov.py','analisar_indicadores_locais.py','testar_regra_mobilidade.py','consolidar_e_auditar_markov.py','comparar_filtro_adaptativo.py','benchmark_custo_computacional_markov.py','simular_execucoes_completas_markov.py']
allowed={'benchmark_custo_computacional_markov.csv':['cpu_ms','cpu_us_por_tentativa'],'execucoes_completas_markov.csv':['cpu_ms'],'resumo_benchmark_markov.csv':['mediana_us','media_us'],'resumo_execucoes_completas_markov.csv':['mediana_cpu_ms','media_cpu_ms']}
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)/'projeto'; shutil.copytree(ROOT,work,ignore=shutil.ignore_patterns('.git','.venv','__pycache__'))
    for step in steps:
        print('EXECUTANDO',step,flush=True)
        subprocess.run([sys.executable,*step.split()],cwd=work,check=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
    for f in sorted((ROOT/'docs/auditoria/referencia').glob('*.csv')):
        a=pd.read_csv(f);b=pd.read_csv(work/f.name); cols=allowed.get(f.name,[])
        pd.testing.assert_frame_equal(a.drop(columns=cols),b.drop(columns=cols),check_exact=False,rtol=1e-7,atol=1e-7)
        print('REPRODUZIDO',f.name,'(CPU excluída da igualdade)' if cols else '')
    print('AUDITORIA CONCLUÍDA')
