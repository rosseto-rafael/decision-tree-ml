# Decision Tree - Implementação Didática

Uma implementação educacional completa do algoritmo Decision Tree em Python, criada para fins acadêmicos e de aprendizado.

## 📚 Visão Geral

Este projeto implementa tanto **DecisionTreeClassifier** quanto **DecisionTreeRegressor** de forma didática, mostrando como funcionam internamente os algoritmos de árvore de decisão. O código é amplamente comentado e inclui explicações dos conceitos matemáticos utilizados.

## 🎯 Objetivos Educacionais

- Compreender como funciona o algoritmo de Decision Tree internamente
- Aprender sobre medidas de impureza (Entropia e MSE)
- Entender critérios de divisão (Ganho de Informação e Redução de MSE)
- Visualizar como a árvore toma decisões
- Comparar com implementações profissionais (scikit-learn)

## 📁 Estrutura do Projeto

```
decision-tree/
├── decision_tree.py          # Implementação principal dos algoritmos
├── exemplos_uso.py          # Exemplos práticos e demonstrações
├── requirements.txt         # Dependências do projeto
└── README.md               # Este arquivo
```

## 🚀 Como Usar

### 1. Instalação das Dependências

```bash
pip install -r requirements.txt
```

### 2. Executar os Exemplos

```bash
python exemplos_uso.py
```

### 3. Usar em Seus Próprios Projetos

```python
from decision_tree import DecisionTreeClassifier, DecisionTreeRegressor
import numpy as np

# Exemplo de Classificação
X = np.array([[25, 60], [30, 40], [22, 80]])
y = np.array([1, 1, 0])

clf = DecisionTreeClassifier(max_depth=3)
clf.fit(X, y, feature_names=['Temperatura', 'Umidade'])
clf.print_tree()  # Visualiza a estrutura da árvore

# Fazer predições
predictions = clf.predict([[24, 55]])
```

## 🧮 Conceitos Implementados

### DecisionTreeClassifier

- **Medida de Impureza**: Entropia
  - `Entropia = -Σ(p_i * log2(p_i))`
- **Critério de Divisão**: Ganho de Informação
  - `Ganho = Entropia_pai - Σ(peso_i * Entropia_i)`
- **Predição**: Classe majoritária na folha

### DecisionTreeRegressor

- **Medida de Impureza**: MSE (Mean Squared Error)
  - `MSE = (1/n) * Σ(y_i - ȳ)²`
- **Critério de Divisão**: Redução do MSE
- **Predição**: Média dos valores na folha

## 🛠️ Parâmetros Principais

- `max_depth`: Profundidade máxima da árvore
- `min_samples_split`: Número mínimo de amostras para dividir um nó
- `min_samples_leaf`: Número mínimo de amostras em uma folha

## 📊 Exemplos Incluídos

1. **Classificação com Dataset Sintético**: Demonstra o uso básico do classificador
2. **Regressão com Dataset Sintético**: Mostra como funciona a regressão
3. **Dataset Simples "Jogar Tênis"**: Exemplo interpretável para entendimento
4. **Comparação com Scikit-learn**: Valida nossa implementação
5. **Visualização 2D**: Mostra as regiões de decisão graficamente

## 🔍 Exemplo de Saída da Árvore

```
Root: Umidade <= 75.000 (amostras: 10, entropia: 0.971)
  ├─ Sim: Classe: 1 (amostras: 6, entropia: 0.000)
  └─ Não: Temperatura <= 20.500 (amostras: 4, entropia: 1.000)
      ├─ Sim: Classe: 0 (amostras: 2, entropia: 0.000)
      └─ Não: Classe: 1 (amostras: 2, entropia: 0.000)
```

## 📈 Vantagens das Decision Trees

- **Alta Interpretabilidade**: Fácil de entender e explicar
- **Sem Pré-processamento**: Não requer normalização dos dados
- **Versatilidade**: Funciona com features categóricas e numéricas
- **Captura Não-linearidade**: Modela relações complexas

## ⚠️ Limitações

- **Overfitting**: Tendência a memorizar os dados de treino
- **Instabilidade**: Pequenas mudanças podem gerar árvores diferentes
- **Bias**: Favorece features com mais valores únicos
- **Linearidade**: Dificuldade com relações lineares simples

## 🔬 Para Estudos Avançados

Após dominar estes conceitos básicos, considere estudar:

- **Random Forest**: Ensemble de múltiplas árvores
- **Gradient Boosting**: Árvores sequenciais que corrigem erros
- **Técnicas de Poda**: Redução do overfitting
- **Cross-validation**: Seleção robusta de hiperparâmetros

## 🤝 Contribuições

Este é um projeto educacional. Contribuições que melhorem a didática e clareza são bem-vindas!

## 📝 Licença

Este projeto é de domínio público e pode ser usado livremente para fins educacionais.

---

**Nota**: Esta implementação foi criada com foco na clareza e educação, não na performance. Para uso em produção, recomenda-se utilizar bibliotecas otimizadas como scikit-learn.
