"""
Exemplos de Uso das Decision Trees Didáticas
==========================================

Este arquivo contém exemplos práticos de como usar as implementações
de Decision Tree para classificação e regressão.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
from decision_tree import DecisionTreeClassifier, DecisionTreeRegressor


def exemplo_classificacao():
    """
    Exemplo prático de uso do DecisionTreeClassifier.
    """
    print("=" * 50)
    print("EXEMPLO: CLASSIFICAÇÃO")
    print("=" * 50)
    
    # Gera dataset sintético para classificação
    print("1. Gerando dataset sintético...")
    X, y = make_classification(
        n_samples=200,
        n_features=4,
        n_informative=3,
        n_redundant=1,
        n_classes=3,
        random_state=42
    )
    
    # Nomes das features para melhor interpretação
    feature_names = ['Altura', 'Peso', 'Idade', 'Renda']
    
    # Divide em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    print(f"Dataset: {X.shape[0]} amostras, {X.shape[1]} features")
    print(f"Treino: {X_train.shape[0]} amostras")
    print(f"Teste: {X_test.shape[0]} amostras")
    print(f"Classes: {np.unique(y)}")
    
    # Treina o modelo
    print("\n2. Treinando Decision Tree Classifier...")
    clf = DecisionTreeClassifier(
        max_depth=5,
        min_samples_split=5,
        min_samples_leaf=2
    )
    clf.fit(X_train, y_train, feature_names=feature_names)
    
    # Faz predições
    print("\n3. Fazendo predições...")
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Acurácia: {accuracy:.3f}")
    
    # Mostra algumas predições
    print("\n4. Exemplos de predições:")
    for i in range(min(5, len(X_test))):
        print(f"Amostra {i+1}: Real={y_test[i]}, Predito={y_pred[i]}")
    
    # Mostra a estrutura da árvore
    print("\n5. Estrutura da árvore:")
    clf.print_tree()
    
    return clf


def exemplo_regressao():
    """
    Exemplo prático de uso do DecisionTreeRegressor.
    """
    print("\n" + "=" * 50)
    print("EXEMPLO: REGRESSÃO")
    print("=" * 50)
    
    # Gera dataset sintético para regressão
    print("1. Gerando dataset sintético...")
    X, y = make_regression(
        n_samples=200,
        n_features=3,
        noise=0.1,
        random_state=42
    )
    
    feature_names = ['Tamanho_Casa', 'Numero_Quartos', 'Localizacao']
    
    # Divide em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    print(f"Dataset: {X.shape[0]} amostras, {X.shape[1]} features")
    print(f"Treino: {X_train.shape[0]} amostras")
    print(f"Teste: {X_test.shape[0]} amostras")
    print(f"Faixa de valores alvo: [{y.min():.2f}, {y.max():.2f}]")
    
    # Treina o modelo
    print("\n2. Treinando Decision Tree Regressor...")
    reg = DecisionTreeRegressor(
        max_depth=6,
        min_samples_split=5,
        min_samples_leaf=3
    )
    reg.fit(X_train, y_train, feature_names=feature_names)
    
    # Faz predições
    print("\n3. Fazendo predições...")
    y_pred = reg.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    
    print(f"MSE: {mse:.3f}")
    print(f"RMSE: {rmse:.3f}")
    
    # Mostra algumas predições
    print("\n4. Exemplos de predições:")
    for i in range(min(5, len(X_test))):
        print(f"Amostra {i+1}: Real={y_test[i]:.2f}, Predito={y_pred[i]:.2f}, "
              f"Erro={abs(y_test[i] - y_pred[i]):.2f}")
    
    # Mostra a estrutura da árvore (apenas os primeiros níveis)
    print("\n5. Estrutura da árvore (primeiros níveis):")
    reg.print_tree()
    
    return reg


def exemplo_dataset_simples():
    """
    Exemplo com dataset muito simples para entender melhor o funcionamento.
    """
    print("\n" + "=" * 50)
    print("EXEMPLO: DATASET SIMPLES PARA ENTENDIMENTO")
    print("=" * 50)
    
    # Dataset simples e interpretável
    print("1. Criando dataset simples...")
    
    # Features: [Temperatura, Umidade]
    X = np.array([
        [25, 60],  # Ensolarado
        [30, 40],  # Ensolarado  
        [22, 80],  # Nublado
        [18, 90],  # Chuvoso
        [15, 95],  # Chuvoso
        [28, 45],  # Ensolarado
        [20, 85],  # Nublado
        [16, 92],  # Chuvoso
        [26, 50],  # Ensolarado
        [19, 88],  # Nublado
    ])
    
    # Labels: 0=Não Jogar, 1=Jogar
    y = np.array([1, 1, 1, 0, 0, 1, 1, 0, 1, 0])
    
    feature_names = ['Temperatura', 'Umidade']
    
    print("Dataset 'Jogar Tênis':")
    print("Features: Temperatura (°C), Umidade (%)")
    print("Target: 0=Não Jogar, 1=Jogar")
    print("\nDados:")
    for i, (temp, umid) in enumerate(X):
        decisao = "Jogar" if y[i] == 1 else "Não Jogar"
        print(f"  Temp: {temp}°C, Umidade: {umid}% → {decisao}")
    
    # Treina o classificador
    print("\n2. Treinando classificador...")
    clf = DecisionTreeClassifier(max_depth=3, min_samples_split=2)
    clf.fit(X, y, feature_names=feature_names)
    
    # Mostra a árvore completa
    print("\n3. Árvore de decisão resultante:")
    clf.print_tree()
    
    # Testa algumas predições
    print("\n4. Testando predições:")
    test_cases = [
        [24, 55],  # Temperatura média, umidade média
        [17, 95],  # Frio e muito úmido
        [32, 30],  # Quente e seco
    ]
    
    for temp, umid in test_cases:
        pred = clf.predict(np.array([[temp, umid]]))[0]
        decisao = "Jogar" if pred == 1 else "Não Jogar"
        print(f"  Temp: {temp}°C, Umidade: {umid}% → {decisao}")


def comparar_com_sklearn():
    """
    Compara os resultados com a implementação do scikit-learn.
    """
    print("\n" + "=" * 50)
    print("COMPARAÇÃO COM SCIKIT-LEARN")
    print("=" * 50)
    
    from sklearn.tree import DecisionTreeClassifier as SklearnClassifier
    
    # Gera dataset
    X, y = make_classification(
        n_samples=100,
        n_features=4,
        n_informative=2,
        n_redundant=1,
        n_classes=2,
        random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    # Nossa implementação
    print("1. Testando nossa implementação...")
    our_clf = DecisionTreeClassifier(max_depth=5, min_samples_split=5)
    our_clf.fit(X_train, y_train)
    our_pred = our_clf.predict(X_test)
    our_accuracy = accuracy_score(y_test, our_pred)
    
    # Scikit-learn
    print("2. Testando scikit-learn...")
    sklearn_clf = SklearnClassifier(max_depth=5, min_samples_split=5, random_state=42)
    sklearn_clf.fit(X_train, y_train)
    sklearn_pred = sklearn_clf.predict(X_test)
    sklearn_accuracy = accuracy_score(y_test, sklearn_pred)
    
    print(f"\nResultados:")
    print(f"Nossa implementação - Acurácia: {our_accuracy:.3f}")
    print(f"Scikit-learn        - Acurácia: {sklearn_accuracy:.3f}")
    print(f"Diferença: {abs(our_accuracy - sklearn_accuracy):.3f}")
    
    # Nota sobre diferenças
    print("\nNota: Pequenas diferenças são esperadas devido a:")
    print("- Diferentes critérios de desempate")
    print("- Diferentes implementações de detalhes algorítmicos")
    print("- Nossa implementação é mais simples e didática")


def visualizar_arvore_simples():
    """
    Cria uma visualização simples da árvore de decisão.
    """
    print("\n" + "=" * 50)
    print("VISUALIZAÇÃO DA ÁRVORE")
    print("=" * 50)
    
    # Dataset bidimensional para visualização
    np.random.seed(42)
    X = np.random.randn(100, 2)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    
    # Treina o modelo
    clf = DecisionTreeClassifier(max_depth=3)
    clf.fit(X, y, feature_names=['X1', 'X2'])
    
    print("Árvore treinada com dataset 2D:")
    clf.print_tree()
    
    # Cria visualização dos dados
    plt.figure(figsize=(12, 5))
    
    # Subplot 1: Dados originais
    plt.subplot(1, 2, 1)
    colors = ['red', 'blue']
    for i in range(2):
        mask = y == i
        plt.scatter(X[mask, 0], X[mask, 1], c=colors[i], 
                   label=f'Classe {i}', alpha=0.7)
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.title('Dataset Original')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Subplot 2: Predições do modelo
    plt.subplot(1, 2, 2)
    
    # Cria grade para visualizar as regiões de decisão
    h = 0.1
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Faz predições na grade
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z = clf.predict(grid_points)
    Z = Z.reshape(xx.shape)
    
    # Plota as regiões de decisão
    plt.contourf(xx, yy, Z, alpha=0.4, cmap=plt.cm.RdYlBu)
    
    # Plota os pontos originais
    for i in range(2):
        mask = y == i
        plt.scatter(X[mask, 0], X[mask, 1], c=colors[i], 
                   label=f'Classe {i}', alpha=0.8)
    
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.title('Regiões de Decisão')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('decision_tree_visualization.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nVisualização salva como 'decision_tree_visualization.png'")


if __name__ == "__main__":
    """
    Executa todos os exemplos em sequência.
    """
    print("Decision Tree - Implementação Didática")
    print("Executando exemplos de uso...\n")
    
    # Executa os exemplos
    clf = exemplo_classificacao()
    reg = exemplo_regressao()
    exemplo_dataset_simples()
    comparar_com_sklearn()
    
    # Visualização (opcional, requer matplotlib)
    try:
        visualizar_arvore_simples()
    except Exception as e:
        print(f"\nNão foi possível criar a visualização: {e}")
        print("Certifique-se de ter o matplotlib instalado: pip install matplotlib")
    
    print("\n" + "=" * 50)
    print("RESUMO DOS CONCEITOS IMPLEMENTADOS")
    print("=" * 50)
    print("""
    1. CLASSIFICAÇÃO:
       - Medida de impureza: Entropia
       - Critério de divisão: Ganho de Informação
       - Predição: Classe majoritária na folha
    
    2. REGRESSÃO:
       - Medida de impureza: MSE (Mean Squared Error)
       - Critério de divisão: Redução do MSE
       - Predição: Média dos valores na folha
    
    3. CRITÉRIOS DE PARADA:
       - Profundidade máxima (max_depth)
       - Número mínimo de amostras para dividir (min_samples_split)
       - Número mínimo de amostras na folha (min_samples_leaf)
       - Impureza mínima (para regressão)
    
    4. VANTAGENS DAS DECISION TREES:
       - Interpretabilidade alta
       - Não requer normalização dos dados
       - Lida bem com features categóricas e numéricas
       - Captura relações não-lineares
    
    5. LIMITAÇÕES:
       - Tendência ao overfitting
       - Instabilidade (pequenas mudanças nos dados podem gerar árvores diferentes)
       - Bias para features com mais valores únicos
       - Dificuldade com relações lineares simples
    """)
    
    print("\nPara estudos mais avançados, considere:")
    print("- Random Forest (ensemble de árvores)")
    print("- Gradient Boosting Trees")
    print("- Técnicas de poda (pruning)")
    print("- Cross-validation para seleção de hiperparâmetros")
