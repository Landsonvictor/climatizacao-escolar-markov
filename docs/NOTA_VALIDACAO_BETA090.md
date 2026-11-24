# Validação independente da variante adaptativa (β = 0,90)

## Protocolo

- Instâncias independentes previamente definidas: 30 casos (10 por n = 8, 10 e 12), `SEED_HOLDOUT = 20261201`, amostragem determinada por `sample_holdout`.
- Ponto inicial, cardinalidade máxima, custos e matrículas definidos pelos scripts históricos.
- Política por estado: usar 1-swap se houver vizinho viável de matrículas estritamente maiores; caso contrário usar 10% de 1-swap e 90% de 2-swap.
- As propostas inviáveis e o tempo de permanência contam como tentativas.
- `β = 0,90` foi selecionado entre os valores **inferiores a 1** usando exclusivamente os resultados de desenvolvimento já registrados; não foi recalibrado no conjunto independente.
- Código adiciona nova análise; nenhum resultado histórico é sobrescrito.

## Garantia matemática

No espaço finito de todas as soluções orçamentariamente viáveis de cardinalidade máxima, o grafo de 1-swap é conexo para custos não negativos e limite orçamentário aditivo. A política adaptativa preserva pelo menos 10% das probabilidades de cada aresta 1-swap nos estados em que ativa 2-swap; nos demais estados usa 1-swap integralmente. Portanto, a cadeia é irreducível. A autotransição explícita tem probabilidade ≥ 1/2 e assegura aperiodicidade. A cadeia é ergódica.

Encerrando na primeira chegada a qualquer ótimo global do espaço, a cadeia modificada torna os estados ótimos absorventes. Para estados transientes, `B=(I-Q)^(-1)R` e `t=(I-Q)^(-1)1`. Absorção total tem probabilidade 1 e o tempo esperado de absorção coincide com o hitting time da cadeia original.

## Resultado do conjunto independente (30 instâncias)

| n | Instâncias | Melhora | Piora | Empate | Média do ganho percentual | Mediana 1-swap | Mediana beta=.90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | 10 | 1 | 0 | 9 | +1,3601% | 54,7517 | 54,7517 |
| 10 | 10 | 2 | 1 | 7 | +0,3993% | 91,6528 | 94,4055 |
| 12 | 10 | 2 | 1 | 7 | -0,5092% | 164,5933 | 170,3974 |
| Total | 30 | 5 | 2 | 23 | +0,4167% | 72,2414 | 67,5360 |

Ganhos percentuais de instâncias com ponto inicial já ótimo são definidos como zero para a média, não como divisões indefinidas. Excluindo as 7 instâncias com início ótimo, o ganho percentual médio das 23 restantes é +0,5435%.

- 30/30 cadeias verificadas numericamente como irreducíveis e aperiódicas.
- Soma das probabilidades de absorção desde o início: 1,0 em todos os casos (dentro da precisão numérica).
- Maior diferença entre tempo de absorção e `expected_time`: 2,16 × 10^-12 tentativas.
- Tempos de referência do 1-swap coincidem exatamente com o CSV da validação anterior.
- Comparação descritiva; sem alegação de superioridade estatística ou extrapolação para instâncias maiores.

## Executar

Coloque `validar_adaptativo_beta090.py` na raiz do repositório junto aos scripts históricos e execute:

```bash
python validar_adaptativo_beta090.py
```

O programa gera na mesma pasta `validacao_beta090_30_casos.csv` e `validacao_beta090_resumo.csv`. Para preservar histórico, recomenda-se executar em uma cópia do projeto e transferir as duas saídas para `results/` após conferência.
