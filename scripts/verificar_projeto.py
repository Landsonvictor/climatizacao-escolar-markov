"""Auditoria rápida e somente de leitura da base experimental."""
from pathlib import Path
import json, numpy as np, pandas as pd
r = Path(__file__).resolve().parent.parent
d = pd.read_csv(r/'data'/'cenario_misto_climatizacao_2025.csv', dtype={'codigo_escola':str})
e=json.loads((r/'docs/totais_verificados.json').read_text(encoding='utf-8'))
assert d.codigo_escola.is_unique and len(d)==e['rows']
assert d[['deficit_salas','matriculas','custo_misto_estimado']].notna().all().all()
assert (d.deficit_salas>0).all() and (d.matriculas>=0).all()
assert (d.salas_simples_simuladas+d.salas_intermediarias_simuladas+d.salas_complexas_simuladas ==d.deficit_salas).all()
assert (9000*d.salas_simples_simuladas+15000*d.salas_intermediarias_simuladas+25000*d.salas_complexas_simuladas==d.custo_misto_estimado).all()
assert int(d.deficit_salas.sum())==e['salas']
assert int(d.matriculas.sum())==e['matriculas']
assert int(d.custo_misto_estimado.sum())==e['custo_misto']
print('VERIFICADO:',len(d),'escolas,',int(d.deficit_salas.sum()),'salas,',int(d.matriculas.sum()),'matriculas; custo misto',int(d.custo_misto_estimado.sum()))
