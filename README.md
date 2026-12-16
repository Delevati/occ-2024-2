# Seleção Multitemporal de Mosaicos de Sensoriamento Remoto

Implementação de uma arquitetura de otimização em duas fases para a seleção multitemporal de mosaicos Sentinel-2, desenvolvida no Programa de Pós-Graduação em Informática (PPGI/UFAL).

## Metodologia

- **Fase 1 — Heurística Gulosa:** construção de mosaicos candidatos, cálculo dos atributos agregados, cobertura geográfica, coeficientes de sobreposição espacial e preparação das instâncias de otimização.
- **Fase 2 — Programação Linear Inteira Mista (PLIM):** seleção ótima sobre o conjunto de mosaicos candidatos utilizando IBM ILOG CPLEX.

## Estrutura do Projeto

```text
occ-2024-2/
├── code/
│   ├── download_sentinel2.py
│   ├── phase1_greedy.py
│   ├── phase2_cplex_gamma.py
│   ├── phase2_cplex_monte_carlo.py
│   ├── greedy_utils/
│   └── APA-input/
│       └── recapture/
│           ├── AL/
│           ├── BA/
│           ├── MG-SP-RJ/
│           ├── MT/
│           ├── PI-PE-CE/
│           └── RS/
├── external_utils/
├── dissertacao/
├── defesa-17122026/
├── requirements.txt
└── README.md
```

## Componentes

| Arquivo | Descrição |
|---|---|
| `download_sentinel2.py` | Aquisição de produtos Sentinel-2 pelo CDSE |
| `phase1_greedy.py` | Construção heurística dos mosaicos e preparação das instâncias |
| `phase2_cplex_gamma.py` | Otimização de referência e sensibilidade de gamma |
| `phase2_cplex_monte_carlo.py` | Otimização das instâncias Monte Carlo |
| `greedy_utils/` | Funções auxiliares de processamento |
| `external_utils/` | Módulos auxiliares, validações e geração de figuras |

## Parâmetros de Otimização

### Fase 1

| Parâmetro | Valor |
|---|---:|
| Cobertura efetiva mínima para centralidade | 30% |
| Cobertura geográfica mínima | 2% |
| Cobertura máxima de nuvens | 40% |
| Janela temporal máxima | 5 dias |
| Contribuição incremental mínima | 5% |
| Meta de cobertura geográfica | 85% |

### Fase 2

| Parâmetro | Valor |
|---|---:|
| Número máximo de mosaicos | 6 |
| Sobreposição espacial mínima | 80% |
| Cobertura máxima de nuvens | 40% |
| Penalização por nuvens (gamma) | 0,5 |
| Exclusividade de índices | Ativa |

## Delineamento Experimental

A análise de sensibilidade considera perturbações independentes na cobertura de nuvens e na proporção de pixels válidos, com distribuição uniforme e amplitudes de ±1, ±2,5, ±5 e ±10 pontos percentuais.

São realizadas 30 repetições por configuração experimental, considerando seis áreas de estudo.

| Experimento | Instâncias |
|---|---:|
| Referência | 6 |
| Monte Carlo — cobertura de nuvens | 720 |
| Monte Carlo — pixels válidos | 720 |
| Sensibilidade da centralidade | 12 |
| Total de instâncias | 1.458 |

A Fase 2 Monte Carlo contempla 1.440 instâncias de otimização.

## Execução

### Dependências

```bash
pip install -r requirements.txt
```

A execução requer IBM ILOG CPLEX, DOcplex e credenciais CDSE para aquisição das imagens.

### Aquisição

```bash
python code/download_sentinel2.py --help
```

### Fase 1

```bash
python code/phase1_greedy.py --state AL
```

### Fase 2

```bash
python code/phase2_cplex_gamma.py
python code/phase2_cplex_monte_carlo.py
```

Os parâmetros de execução podem ser consultados utilizando a opção `--help` dos respectivos scripts.

## Documentação

- [Dissertação de mestrado](dissertacao/)
- [Apresentação da defesa](defesa-17122026/)