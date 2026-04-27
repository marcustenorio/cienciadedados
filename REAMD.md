# Projeto KDD – Mineração de Dados com Análise de Viés

Este projeto aplica o processo de **KDD (Knowledge Discovery in Databases)** em um dataset público, com foco em mineração de dados, classificação supervisionada e análise crítica de possíveis vieses em atributos sensíveis.

## Objetivo

Avaliar a capacidade de modelos de classificação em prever níveis de renda a partir de atributos socioeconômicos e analisar criticamente o impacto de variáveis sensíveis, como sexo e raça, nas decisões geradas pelos modelos.

## Problema de Mineração de Dados

O problema investigado é:

> Avaliar a capacidade de modelos de classificação em prever renda e identificar possíveis sinais de viés em atributos sensíveis presentes no dataset.

A proposta vai além da acurácia do modelo, buscando compreender se os padrões aprendidos são úteis, interpretáveis e confiáveis.

## Dataset

Foi utilizado o dataset público **Adult / Census Income**, originalmente disponibilizado pelo UCI Machine Learning Repository.

O dataset contém atributos como:

- idade;
- escolaridade;
- ocupação;
- estado civil;
- sexo;
- raça;
- horas trabalhadas por semana;
- ganhos e perdas de capital;
- país de origem;
- classe de renda.

A variável-alvo indica se a renda anual é:

- `<=50K`
- `>50K`

## Processo KDD Aplicado

O projeto segue as principais etapas do KDD:

### 1. Seleção

Escolha do dataset Adult/Census Income e definição do problema de classificação de renda.

### 2. Pré-processamento

Tratamento profissional dos dados, incluindo:

- leitura de arquivo sem cabeçalho;
- criação de cabeçalho estruturado;
- tratamento de valores ausentes representados por `?`;
- limpeza de espaços em atributos textuais;
- análise de duplicatas;
- auditoria inicial do dataset.

### 3. Transformação

Foram aplicadas transformações como:

- criação de faixas etárias;
- criação de faixas de horas trabalhadas;
- transformação logarítmica em variáveis assimétricas;
- codificação de variáveis categóricas;
- padronização de variáveis numéricas.

### 4. Mineração de Dados

Foram utilizados dois modelos supervisionados:

- Regressão Logística;
- Random Forest.

### 5. Avaliação e Interpretação

Foram avaliadas métricas como:

- Accuracy;
- Precision;
- Recall;
- F1-score;
- ROC-AUC;
- Matriz de confusão.

Também foram geradas análises por sexo e raça para avaliar possíveis diferenças de comportamento entre grupos.

## Principais Saídas Geradas

O script gera arquivos `.csv` em formato compatível com Excel em português brasileiro:

- separador de coluna: `;`
- separador decimal: `,`

Arquivos gerados:

- `adult_com_cabecalho.csv`
- `visao_geral_dataset.csv`
- `duplicatas.csv`
- `distribuicao_target.csv`
- `schema_colunas.csv`
- `metricas_modelos.csv`
- `matriz_confusao_logistica.csv`
- `matriz_confusao_random_forest.csv`
- `classification_report_logistica.csv`
- `classification_report_random_forest.csv`
- `cross_validation_logistica.csv`
- `cross_validation_random_forest.csv`
- `predicoes_teste.csv`
- `importancia_variaveis_rf.csv`
- `analise_por_sexo.csv`
- `analise_por_raca.csv`
- `idade_por_classe.csv`
- `horas_por_classe.csv`
- `ocupacao_por_classe.csv`
- `escolaridade_por_classe.csv`

## Resultados Iniciais

Os modelos apresentaram boa capacidade de separação entre as classes, com ROC-AUC próximo de 0,91.

A Regressão Logística apresentou maior recall para a classe de alta renda, enquanto o Random Forest apresentou melhor acurácia e precisão.

Essa diferença evidencia um trade-off importante:

- Regressão Logística identifica mais casos positivos;
- Random Forest é mais conservador, mas mais preciso quando classifica renda alta.

## Análise de Viés

O projeto também analisa atributos sensíveis como sexo e raça.

A análise mostra que diferenças entre grupos já existem no próprio dataset, mas os modelos podem reproduzir ou amplificar esses padrões.

Essa discussão é relevante porque modelos de aprendizado de máquina podem apresentar alta acurácia e, ainda assim, gerar decisões injustas ou pouco confiáveis.

## Relação com Segurança de IA

O viés não é apenas uma questão ética ou estatística. Em sistemas automatizados, padrões enviesados ou previsíveis podem se tornar uma fragilidade explorável.

Modelos que tomam decisões de forma desigual ou previsível podem ser manipulados por agentes maliciosos, especialmente em contextos de:

- segurança de IA;
- governança de modelos;
- análise de risco;
- detecção de fraude;
- sistemas automatizados de decisão.

## Estrutura Esperada do Projeto

```text
kdd/
├── adult-test.csv
├── kdd_adult.py
├── README.md
└── saida_kdd/
    ├── metricas_modelos.csv
    ├── importancia_variaveis_rf.csv
    ├── analise_por_sexo.csv
    ├── analise_por_raca.csv
    └── demais arquivos gerados
