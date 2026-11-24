# Análise estacionária — validação beta = 0,90

Esta extensão **não altera** os experimentos históricos, a definição dos operadores ou o manuscrito.

## Arquivos
- `scripts/analisar_distribuicao_estacionaria_beta090.py`: código reprodutível;
- `results/distribuicao_estacionaria_beta090_30_instancias.csv`: métricas por instância;
- `results/distribuicao_estacionaria_beta090_estados.csv`: probabilidades de cada estado;
- `results/distribuicao_estacionaria_beta090_resumo.csv`: agregados por tamanho e total.

## Requisitos
Requer a base `data/cenario_misto_climatizacao_2025.csv` e as dependências de `requirements.txt`. Requer também `results/validacao_beta090_30_casos.csv` para conferir os tempos de primeira chegada. Se necessário, gere esse arquivo com `python scripts/validar_adaptativo_beta090.py`. Execute a partir da raiz do projeto.

```bash
python scripts/analisar_distribuicao_estacionaria_beta090.py
```

## Método
Para cada instância reproduzida via `SEED_HOLDOUT = 20261201`, são reconstruídos P1, P2 e PA,.90 exatamente como na validação anterior. Resolve-se `(Pᵀ-I)π=0` substituindo uma linha pela restrição `sum(π)=1`. A distribuição estacionária uniforme do 1-swap é confirmada numericamente. Obtêm-se a massa ótima `sum_{s ótimo} π(s)`, a distância de variação total `0.5 sum |πA-π1|`, o valor esperado estacionário de matrículas e o hitting time de referência. As somas das linhas das matrizes e os resíduos `||Pᵀπ-π||∞` são checados.

## Achados principais (descritos, não inferenciais)
- 30 instâncias, das quais 5 possuem apenas um estado viável e necessariamente P1=PA.
- Nas outras 25, a distribuição estacionária adaptativa é não uniforme e a massa dos estados ótimos é maior que sob P1.
- Diferença média de massa ótima: +0,13647483 (13,6475 pontos percentuais).
- Distância média de variação total: 0,159583.
- Melhoria no hitting time: 5 casos; piora: 2 casos; igualdade: 23 casos. Em ambos os casos de piora, a massa estacionária nos ótimos **aumentou**.
- Cada instância possui um único estado ótimo neste lote: resultados sobre probabilidade de absorção distribuída entre vários ótimos exigem outras instâncias.
- O maior resíduo de estacionariedade foi 1,78×10⁻¹⁵.

## Limitações
As mesmas 30 instâncias e o mesmo cenário de custos originais foram reutilizados. A análise é uma caracterização adicional da validação existente, não uma nova amostra externa. Distribuição estacionária da cadeia não absorvente e tempo até primeira chegada ao conjunto ótimo são quantidades diferentes. Não há teste de significância, generalização assintótica ou comparação com novos algoritmos nesta etapa.
