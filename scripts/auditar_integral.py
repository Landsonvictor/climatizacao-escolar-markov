"""Executa toda a sequência em uma cópia do projeto e compara com referências de 07/11."""
from pathlib import Path
import os, subprocess, sys, tempfile, shutil
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
steps=['verificar_projeto.py','gerar_cenario_misto_climatizacao.py data/escolas_custos_uniformes_2025.tsv results/cenario_misto_climatizacao_2025.csv','otimizar_cenario_misto.py','experimento_markov_climatizacao.py','varredura_alpha_markov.py','experimento_duas_fases_markov.py','comparar_30_instancias_markov.py','analisar_armadilhas_2swap.py','comparar_operadores_swap_markov.py','testar_swap_adaptativo_markov.py','analisar_estrutura_adaptativo.py','analisar_escape_armadilhas_markov.py','decompor_ganho_adaptativo_markov.py','validacao_independente_markov.py','diagnosticar_holdout_markov.py','analisar_indicadores_locais.py','testar_regra_mobilidade.py','consolidar_e_auditar_markov.py','comparar_filtro_adaptativo.py','benchmark_custo_computacional_markov.py','simular_execucoes_completas_markov.py']
allowed={'benchmark_custo_computacional_markov.csv':['cpu_ms','cpu_us_por_tentativa'],'execucoes_completas_markov.csv':['cpu_ms'],'resumo_benchmark_markov.csv':['mediana_us','media_us'],'resumo_execucoes_completas_markov.csv':['mediana_cpu_ms','media_cpu_ms']}
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    shutil.copytree(ROOT / 'scripts', work / 'scripts', ignore=shutil.ignore_patterns('__pycache__'))
    (work / 'docs').mkdir()
    shutil.copy2(ROOT / 'docs' / 'totais_verificados.json', work / 'docs' / 'totais_verificados.json')
    (work / 'data').mkdir()
    (work / 'results').mkdir()
    for name in ('escolas_custos_uniformes_2025.tsv', 'cenario_misto_climatizacao_2025.csv'):
        shutil.copy2(ROOT / 'data' / name, work / 'data' / name)

    env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}
    for step in steps:
        print('EXECUTANDO', step, flush=True)
        script, *args = step.split()
        subprocess.run([sys.executable, str(work / 'scripts' / script), *args],
                       cwd=work, check=True, env=env)
        if script == 'gerar_cenario_misto_climatizacao.py':
            name = 'cenario_misto_climatizacao_2025.csv'
            shutil.copy2(work / 'results' / name, work / 'data' / name)

    references = sorted((ROOT / 'docs' / 'auditoria' / 'referencia').glob('*.csv'))
    if not references:
        raise FileNotFoundError('Nenhum CSV histórico encontrado em docs/auditoria/referencia/')
    failures = []
    for reference in references:
        columns = allowed.get(reference.name, [])
        try:
            expected = pd.read_csv(reference).drop(columns=columns)
            actual = pd.read_csv(work / 'results' / reference.name).drop(columns=columns)
            pd.testing.assert_frame_equal(expected, actual, check_exact=False, rtol=1e-7, atol=1e-7)
        except (AssertionError, FileNotFoundError, KeyError) as error:
            failures.append(reference.name)
            print('DIVERGÊNCIA', reference.name, error)
        else:
            print('REPRODUZIDO', reference.name, '(CPU excluída da igualdade)' if columns else '')
    if failures:
        raise SystemExit(f'Auditoria com {len(failures)} divergência(s) de {len(references)} tabelas.')
    print(f'AUDITORIA CONCLUÍDA: {len(references)} tabelas.')
