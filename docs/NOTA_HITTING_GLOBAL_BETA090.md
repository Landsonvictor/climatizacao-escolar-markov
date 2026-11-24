# Análise de hitting time global — β = 0,90

## Objetivo
Comparar, nas mesmas 30 instâncias de validação holdout (n=8,10,12; 10 repetições por grupo), os tempos esperados de primeira chegada ao conjunto ótimo para o kernel 1-swap e a variante adaptativa. Diferentemente da análise histórica que examina apenas o estado guloso, são resolvidos os tempos para **todos os estados viáveis de cardinalidade k\***.

## Definições
Para a cadeia original P, sobre o conjunto de estados não ótimos T, resolvemos `(I-Q) h_T = 1`, com `h(x)=0` para estados ótimos. Calculamos para cada kernel: (a) média uniforme dos `h(x)` em todo o espaço viável, inclusive ótimos; (b) máximo de `h(x)`; (c) `sum_x pi_P(x) h_P(x)`, com pi_P estacionária da **cadeia original não absorvente**; (d) `h(x0)` do início guloso. As três primeiras medidas usam respectivamente uma inicialização uniforme, pior caso e inicialização distribuída conforme a estação de cada cadeia. **A medida (c) não é tempo de recorrência e não equivale a comparação com uma distribuição inicial comum.**

Kernel: probabilidade 1/2 de espera, 1/2 de sorteio de uma troca; movimento inviável gera espera. O adaptativo mistura P1 com P2 apenas quando não há um vizinho 1-swap que melhore matrículas; β=.90. Sementes `20261201 + 1000*n + rep`, com rep iniciando em zero. Validação cruzada contra `results/validacao_beta090_30_casos.csv` obrigatória.

## Resultados reproduzidos
| Indicador | Adaptativo melhor | Pior | Empate |
|---|---:|---:|---:|
| Tempo do início guloso | 5 | 2 | 23 |
| Média uniforme de h | 5 | 2 | 23 |
| Máximo de h | 5 | 2 | 23 |
| Média de h ponderada por π de cada cadeia | 24 | 1 | 5 |

Cinco instâncias tinham somente um estado viável; sete começavam no ótimo. Uma melhoria no valor estacionariamente ponderado não significa necessariamente melhoria no tempo de primeira chegada desde o guloso. Em particular, nas instâncias (n=10, rep=6) e (n=12, rep=1), o adaptativo tem maior massa estacionária ótima, mas hitting time inicial pior.

Resíduo máximo de `(I-Q)h-1`: 1.3323e-13. Resíduo máximo de `P^T*pi-pi`: 1.7764e-15.

Os deltas são definidos `h_1swap - h_adaptativo` (positivo = adaptativo melhor). Médias dos deltas não são percentuais: média uniforme = 0.893797 tentativas; pior caso = 0.430920 tentativas; ponderada por π = 11.171294 tentativas. Não interpretar como teste de significância nem como vantagem geral.

## Uso no repositório reorganizado
Copie `scripts/analisar_hitting_time_global.py` para `scripts/` e os três novos CSVs para `results/`. A execução na raiz do repositório é:

```powershell
python scripts/analisar_hitting_time_global.py
```

O script exige `data/cenario_misto_climatizacao_2025.csv` e `results/validacao_beta090_30_casos.csv`, reutiliza as funções de `scripts/comparar_operadores_swap_markov.py` e `scripts/validacao_independente_markov.py`, e recusa sobrescrever as próprias três saídas se elas já existirem. Para reexecutá-lo após instalar os CSVs, remova ou arquive somente os **três novos arquivos hitting_global_beta090_*.csv** (não os resultados históricos) antes. Para maior rigor, compare os novos valores com os CSVs preservados usando tolerância numérica.

Os dados de escola no pacote de desenvolvimento foram os arquivos previamente fornecidos, **não uma leitura direta da pasta Windows já reorganizada pelo Work**. A execução local definitiva depende da instalação acima e de confirmação do ambiente.
