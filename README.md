# Análise Preditiva de Churn para o Setor Comercial

Este projeto apresenta um script Python robusto para a construção de um modelo de previsão de churn (rotatividade de clientes). Desenvolvido para atender às demandas do setor comercial, o modelo identifica clientes com alta probabilidade de cancelar serviços ou produtos, permitindo a implementação proativa de estratégias de retenção.

## Visão Geral do Projeto

O script `churn_prediction_commercial.py` implementa um fluxo completo de machine learning, desde o carregamento e pré-processamento de dados até o treinamento, avaliação e persistência de um modelo preditivo. A arquitetura do código reflete práticas comuns em ambientes de produção, focando em modularidade e reusabilidade.

## Funcionalidades Principais

- **Carregamento de Dados**: Função dedicada para carregar dados de clientes a partir de um arquivo CSV, com tratamento de erros para garantir a robustez.
- **Pré-processamento de Dados**: Utiliza `ColumnTransformer` para aplicar transformações específicas a diferentes tipos de variáveis (escalonamento para numéricas e One-Hot Encoding para categóricas), garantindo que os dados estejam no formato adequado para o treinamento do modelo.
- **Treinamento de Modelo Preditivo**: Emprega `RandomForestClassifier` como algoritmo principal, otimizado através de `GridSearchCV` para encontrar os melhores hiperparâmetros e maximizar o desempenho preditivo.
- **Avaliação de Desempenho**: Calcula métricas de classificação essenciais, como `classification_report` e `ROC AUC Score`, fornecendo uma visão abrangente da performance do modelo. Inclui também a identificação de um threshold ótimo para o F1-score.
- **Persistência do Modelo**: Salva o modelo treinado em disco usando `joblib`, permitindo sua reutilização em futuras inferências sem a necessidade de retreinamento.
- **Geração de Dados de Exemplo**: Caso o arquivo de dados principal não seja encontrado, o script gera um conjunto de dados sintéticos para demonstração e teste, facilitando a execução inicial.
- **Logging Detalhado**: Implementa um sistema de logging para registrar o progresso e quaisquer avisos ou erros durante a execução, crucial para monitoramento em ambientes de produção.

## Pré-requisitos

Para executar este script, você precisará ter o Python 3.x instalado, juntamente com as seguintes bibliotecas:

- `pandas`
- `numpy`
- `scikit-learn`
- `joblib`

Você pode instalar todas as dependências necessárias utilizando o `pip`:

```bash
pip install pandas numpy scikit-learn joblib
```

## Estrutura de Dados de Entrada

O script espera um arquivo CSV chamado `customer_data.csv` no mesmo diretório de execução. Este arquivo deve conter dados de clientes com uma coluna `Churn` (0 para não-churn, 1 para churn) como variável alvo. As colunas de exemplo geradas pelo script são:

- `CustomerID`: Identificador único do cliente.
- `Age`: Idade do cliente.
- `Gender`: Gênero do cliente.
- `MonthlyCharges`: Gastos mensais do cliente.
- `TotalCharges`: Gastos totais do cliente.
- `Contract`: Tipo de contrato (e.g., 'Month-to-month', 'One year', 'Two year').
- `Tenure`: Tempo de permanência do cliente (em meses).
- `Churn`: Variável alvo (0 ou 1).

Caso seu arquivo de dados tenha um nome diferente ou esteja em outro local, ajuste a variável `data_path` na função `main()`.

## Como Executar

1. Salve o script fornecido como `churn_prediction_commercial.py`.
2. Certifique-se de que o arquivo `customer_data.csv` esteja presente no diretório ou permita que o script gere dados de exemplo.
3. Abra um terminal ou prompt de comando no diretório onde o script e o arquivo de dados estão localizados.
4. Execute o script Python:

```bash
python churn_prediction_commercial.py
```

Ao final da execução, um modelo treinado (`model_churn.joblib`) será salvo no diretório, e um relatório de classificação detalhado será exibido no console.

## Saída Esperada

Após a execução bem-sucedida, o script irá:

- Imprimir logs informativos sobre o carregamento, pré-processamento e treinamento do modelo.
- Exibir um relatório de classificação (`classification_report`) com métricas como precisão, recall e F1-score para cada classe.
- Apresentar o `ROC AUC Score` do modelo no conjunto de teste.
- Indicar o melhor threshold de probabilidade para otimizar o F1-score.
- Salvar o modelo preditivo treinado como `model_churn.joblib`.

## Contribuições

Contribuições são bem-vindas! Sinta-se à vontade para abrir issues para sugestões ou melhorias, ou enviar pull requests com novas funcionalidades ou correções.
