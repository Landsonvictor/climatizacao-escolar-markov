"""Gera custos hipoteticos mistos por escola, sem acesso ou alteracao ao PostgreSQL.
Uso: python scripts/gerar_cenario_misto_climatizacao.py data/entrada.tsv results/saida.csv
Colunas obrigatorias: codigo_escola, nome_escola, deficit_salas, matriculas.
Atribui nivel a cada sala pendente, sem alegar que os niveis foram observados.
"""
import sys
import numpy as np
import pandas as pd

SEMENTE = 20251107
PROBABILIDADES = [0.50, 0.35, 0.15]  # simples, intermediaria, complexa
CUSTOS = [9000, 15000, 25000]  # reais/sala; parametros exploratorios


def gerar(entrada: str, saida: str):
    base = pd.read_csv(entrada, sep='\t', dtype={'codigo_escola': str})
    obrigatorias = ['codigo_escola', 'nome_escola', 'deficit_salas', 'matriculas']
    assert all(c in base for c in obrigatorias), 'Faltam colunas necessarias.'
    assert base.codigo_escola.is_unique, 'Codigo INEP duplicado.'
    assert base[obrigatorias].notna().all().all(), 'Valores ausentes.'
    assert (base.deficit_salas > 0).all(), 'A amostra deve conter somente escolas com deficit.'
    assert (base.matriculas >= 0).all(), 'Matriculas invalidas.'
    base = base.sort_values('codigo_escola').reset_index(drop=True)
    rng = np.random.default_rng(SEMENTE)
    contagens = np.array([rng.multinomial(int(d), PROBABILIDADES) for d in base.deficit_salas])
    for j, c in enumerate(['salas_simples_simuladas', 'salas_intermediarias_simuladas', 'salas_complexas_simuladas']):
        base[c] = contagens[:, j]
    base['custo_misto_estimado'] = contagens @ np.array(CUSTOS)
    assert (contagens.sum(axis=1) == base.deficit_salas).all()
    assert (base.custo_misto_estimado > 0).all()
    base['cenario'] = 'misto_simulado_50_35_15'
    base['semente'] = SEMENTE
    base.to_csv(saida, index=False, encoding='utf-8-sig')
    print('Escolas:', len(base))
    print('Salas:', int(base.deficit_salas.sum()))
    print('Matrículas:', int(base.matriculas.sum()))
    print('Simples/intermediaria/complexa:', list(map(int, contagens.sum(axis=0))))
    print('Custo misto (R$):', int(base.custo_misto_estimado.sum()))
    print('Arquivo:', saida)

if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('Uso: python scripts/gerar_cenario_misto_climatizacao.py data/entrada.tsv results/saida.csv')
    gerar(sys.argv[1], sys.argv[2])
