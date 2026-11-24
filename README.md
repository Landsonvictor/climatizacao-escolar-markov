# Climatização escolar: operadores de troca e tempo de primeira chegada

Pacote de pesquisa para reproduzir experimentos de alocação de orçamento de climatização escolar em Fortaleza com dados derivados do Censo Escolar 2025 e custos **simulados**. **Não é um repositório GitHub publicado:** importe este diretório para um repositório próprio.

## Dados auditados

- 272 escolas com déficit; 4095 salas pendentes; 202,601 matrículas nas escolas candidatas.
- Categorias simuladas de salas: [1998, 1500, 597]; total misto R$ 55,407,000.
- Fonte/transformação e ressalvas: `docs/metodologia_e_limitacoes.md`.
- Dados-fonte derivados: `data/escolas_custos_uniformes_2025.tsv`. Não é necessário pgAdmin/servidor SQL para executar os experimentos.

## Como executar (Python 3.11+ recomendado)

```bash
python -m venv .venv
# ative o ambiente virtual em seu sistema
pip install -r requirements.txt
python verificar_projeto.py
```

Os scripts históricos permanecem **na raiz** para conservar as referências relativas internas, e também estão copiados em `scripts/` apenas para consulta. **Execute sempre da raiz**, não diretamente da pasta `scripts/`.

Para refazer o cenário simulado, sem sobrescrever o arquivo registrado:

```bash
python gerar_cenario_misto_climatizacao.py data/escolas_custos_uniformes_2025.tsv cenario_teste.csv
```

Para executar as etapas principais sequencialmente em cópia do projeto (algumas podem levar tempo):

```bash
python comparar_30_instancias_markov.py
python testar_swap_adaptativo_markov.py
python validacao_independente_markov.py
python testar_regra_mobilidade.py
python consolidar_e_auditar_markov.py
```

**Atenção:** alguns scripts escrevem arquivos CSV na raiz. Os resultados anteriormente registrados também estão preservados em `results/`. Faça a execução numa cópia para comparar. Scripts de benchmark podem demorar mais ou variar por hardware.

## Colab

Abra `notebooks/reproducao_colab.ipynb` no Google Colab e envie o arquivo ZIP do pacote quando solicitado. O notebook verifica a base e executa uma instância pequena.

## Organização

- `data/`: dados derivados e cenário de entrada
- `results/`: tabelas de resultados registradas
- `scripts/`: cópias organizadas dos scripts
- `docs/`: método, limitações, síntese, ambiente e totais verificados
- `notebooks/`: notebook para Colab

## Divulgação e cautelas

Não adicione credenciais, dados identificáveis de alunos, PDFs de artigos protegidos nem dumps completos do banco. Conferir licença de dados, dependências e resultados antes da submissão do artigo.

## Auditoria de 18/11/2026

Foi executada a sequência completa de 21 scripts em ambiente Linux/Python 3.13.5. Das 38 tabelas, 34 coincidiram com as referências anteriores (tolerância numérica 1e-7); as quatro restantes diferiram somente nas medidas de CPU. Os logs e referências estão em `docs/auditoria/`. A reprodução não equivale a validação da fonte original do INEP ou da novidade científica.

Para reproduzir a sequência integral, a partir da raiz:

```bash
python auditar_integral.py
```

O script usa uma cópia temporária, sem sobrescrever os resultados do repositório. Para aproximar o ambiente testado, consulte `requirements-auditoria.txt` e `docs/auditoria/ambiente.txt`.

O export bibliográfico de terceiros foi retirado do pacote de publicação por não ser necessário aos experimentos. Os tempos de CPU atuais na raiz são os da auditoria; os anteriores permanecem nas referências.
