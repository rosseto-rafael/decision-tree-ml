"""
Implementação Didática de Decision Tree
=====================================

Esta implementação foi criada para fins educacionais, mostrando como funciona
internamente o algoritmo de Decision Tree tanto para classificação quanto regressão.

Autor: Implementação didática para estudos acadêmicos
"""

import numpy as np
from collections import Counter
import matplotlib.pyplot as plt
from typing import Union, List, Tuple, Optional


class Node:
    """
    Classe que representa um nó da árvore de decisão.
    
    Attributes:
        feature_index: Índice da feature usada para divisão
        threshold: Valor limite para divisão
        left: Nó filho à esquerda
        right: Nó filho à direita
        value: Valor do nó (para folhas)
        samples: Número de amostras no nó
        impurity: Medida de impureza do nó
    """
    
    def __init__(self):
        self.feature_index = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = None
        self.samples = 0
        self.impurity = 0.0
        
    def is_leaf(self) -> bool:
        """Verifica se o nó é uma folha."""
        return self.value is not None


class DecisionTreeClassifier:
    """
    Implementação didática de Decision Tree para Classificação.
    
    Utiliza entropia como medida de impureza e ganho de informação
    para seleção da melhor divisão.
    """
    
    def __init__(self, max_depth: int = 10, min_samples_split: int = 2, 
                 min_samples_leaf: int = 1):
        """
        Parâmetros:
            max_depth: Profundidade máxima da árvore
            min_samples_split: Número mínimo de amostras para dividir um nó
            min_samples_leaf: Número mínimo de amostras em uma folha
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root = None
        self.feature_names = None
        
    def entropy(self, y: np.ndarray) -> float:
        """
        Calcula a entropia de um conjunto de labels.
        
        Entropia = -Σ(p_i * log2(p_i))
        onde p_i é a proporção da classe i
        """
        if len(y) == 0:
            return 0
            
        # Conta a frequência de cada classe
        class_counts = Counter(y)
        total_samples = len(y)
        
        entropy = 0.0
        for count in class_counts.values():
            if count > 0:
                probability = count / total_samples
                entropy -= probability * np.log2(probability)
                
        return entropy
    
    def information_gain(self, y: np.ndarray, y_left: np.ndarray, 
                        y_right: np.ndarray) -> float:
        """
        Calcula o ganho de informação de uma divisão.
        
        Ganho = Entropia_pai - (peso_esq * Entropia_esq + peso_dir * Entropia_dir)
        """
        total_samples = len(y)
        left_weight = len(y_left) / total_samples
        right_weight = len(y_right) / total_samples
        
        parent_entropy = self.entropy(y)
        weighted_entropy = (left_weight * self.entropy(y_left) + 
                           right_weight * self.entropy(y_right))
        
        return parent_entropy - weighted_entropy
    
    def best_split(self, X: np.ndarray, y: np.ndarray) -> Tuple[int, float, float]:
        """
        Encontra a melhor divisão para um conjunto de dados.
        
        Returns:
            Tupla com (índice_feature, threshold, ganho_informação)
        """
        best_gain = -1
        best_feature = None
        best_threshold = None
        
        n_features = X.shape[1]
        
        for feature_idx in range(n_features):
            feature_values = X[:, feature_idx]
            thresholds = np.unique(feature_values)
            
            for threshold in thresholds:
                # Divide os dados baseado no threshold
                left_mask = feature_values <= threshold
                right_mask = ~left_mask
                
                if np.sum(left_mask) < self.min_samples_leaf or \
                   np.sum(right_mask) < self.min_samples_leaf:
                    continue
                
                y_left = y[left_mask]
                y_right = y[right_mask]
                
                gain = self.information_gain(y, y_left, y_right)
                
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold
        
        return best_feature, best_threshold, best_gain
    
    def build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> Node:
        """
        Constrói recursivamente a árvore de decisão.
        """
        node = Node()
        node.samples = len(y)
        node.impurity = self.entropy(y)
        
        # Critérios de parada
        if (depth >= self.max_depth or 
            len(y) < self.min_samples_split or 
            len(np.unique(y)) == 1):
            
            # Cria folha com a classe mais comum
            node.value = Counter(y).most_common(1)[0][0]
            return node
        
        # Encontra a melhor divisão
        feature_idx, threshold, gain = self.best_split(X, y)
        
        if feature_idx is None or gain <= 0:
            # Não há divisão útil, cria folha
            node.value = Counter(y).most_common(1)[0][0]
            return node
        
        # Configura o nó interno
        node.feature_index = feature_idx
        node.threshold = threshold
        
        # Divide os dados
        left_mask = X[:, feature_idx] <= threshold
        right_mask = ~left_mask
        
        # Constrói subárvores recursivamente
        node.left = self.build_tree(X[left_mask], y[left_mask], depth + 1)
        node.right = self.build_tree(X[right_mask], y[right_mask], depth + 1)
        
        return node
    
    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: List[str] = None):
        """
        Treina o modelo com os dados fornecidos.
        """
        self.feature_names = feature_names or [f"feature_{i}" for i in range(X.shape[1])]
        self.root = self.build_tree(X, y)
        
    def predict_sample(self, x: np.ndarray, node: Node) -> Union[int, float]:
        """
        Prediz a classe de uma única amostra.
        """
        if node.is_leaf():
            return node.value
        
        if x[node.feature_index] <= node.threshold:
            return self.predict_sample(x, node.left)
        else:
            return self.predict_sample(x, node.right)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Prediz as classes para um conjunto de amostras.
        """
        return np.array([self.predict_sample(x, self.root) for x in X])
    
    def print_tree(self, node: Node = None, depth: int = 0, prefix: str = "Root: "):
        """
        Imprime a estrutura da árvore de forma legível.
        """
        if node is None:
            node = self.root
            
        if node.is_leaf():
            print(f"{'  ' * depth}{prefix}Classe: {node.value} "
                  f"(amostras: {node.samples}, entropia: {node.impurity:.3f})")
        else:
            feature_name = self.feature_names[node.feature_index]
            print(f"{'  ' * depth}{prefix}{feature_name} <= {node.threshold:.3f} "
                  f"(amostras: {node.samples}, entropia: {node.impurity:.3f})")
            
            self.print_tree(node.left, depth + 1, "├─ Sim: ")
            self.print_tree(node.right, depth + 1, "└─ Não: ")


class DecisionTreeRegressor:
    """
    Implementação didática de Decision Tree para Regressão.
    
    Utiliza MSE (Mean Squared Error) como medida de impureza.
    """
    
    def __init__(self, max_depth: int = 10, min_samples_split: int = 2, 
                 min_samples_leaf: int = 1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root = None
        self.feature_names = None
        
    def mse(self, y: np.ndarray) -> float:
        """
        Calcula o Mean Squared Error (MSE) de um conjunto de valores.
        
        MSE = (1/n) * Σ(y_i - ȳ)²
        """
        if len(y) == 0:
            return 0
        
        mean_y = np.mean(y)
        return np.mean((y - mean_y) ** 2)
    
    def mse_reduction(self, y: np.ndarray, y_left: np.ndarray, 
                     y_right: np.ndarray) -> float:
        """
        Calcula a redução do MSE após uma divisão.
        """
        total_samples = len(y)
        left_weight = len(y_left) / total_samples
        right_weight = len(y_right) / total_samples
        
        parent_mse = self.mse(y)
        weighted_mse = (left_weight * self.mse(y_left) + 
                       right_weight * self.mse(y_right))
        
        return parent_mse - weighted_mse
    
    def best_split(self, X: np.ndarray, y: np.ndarray) -> Tuple[int, float, float]:
        """
        Encontra a melhor divisão para minimizar o MSE.
        """
        best_reduction = -1
        best_feature = None
        best_threshold = None
        
        n_features = X.shape[1]
        
        for feature_idx in range(n_features):
            feature_values = X[:, feature_idx]
            thresholds = np.unique(feature_values)
            
            for threshold in thresholds:
                left_mask = feature_values <= threshold
                right_mask = ~left_mask
                
                if np.sum(left_mask) < self.min_samples_leaf or \
                   np.sum(right_mask) < self.min_samples_leaf:
                    continue
                
                y_left = y[left_mask]
                y_right = y[right_mask]
                
                reduction = self.mse_reduction(y, y_left, y_right)
                
                if reduction > best_reduction:
                    best_reduction = reduction
                    best_feature = feature_idx
                    best_threshold = threshold
        
        return best_feature, best_threshold, best_reduction
    
    def build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> Node:
        """
        Constrói recursivamente a árvore de regressão.
        """
        node = Node()
        node.samples = len(y)
        node.impurity = self.mse(y)
        
        # Critérios de parada
        if (depth >= self.max_depth or 
            len(y) < self.min_samples_split or 
            self.mse(y) < 1e-7):
            
            # Cria folha com a média dos valores
            node.value = np.mean(y)
            return node
        
        # Encontra a melhor divisão
        feature_idx, threshold, reduction = self.best_split(X, y)
        
        if feature_idx is None or reduction <= 0:
            node.value = np.mean(y)
            return node
        
        # Configura o nó interno
        node.feature_index = feature_idx
        node.threshold = threshold
        
        # Divide os dados
        left_mask = X[:, feature_idx] <= threshold
        right_mask = ~left_mask
        
        # Constrói subárvores recursivamente
        node.left = self.build_tree(X[left_mask], y[left_mask], depth + 1)
        node.right = self.build_tree(X[right_mask], y[right_mask], depth + 1)
        
        return node
    
    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: List[str] = None):
        """
        Treina o modelo de regressão.
        """
        self.feature_names = feature_names or [f"feature_{i}" for i in range(X.shape[1])]
        self.root = self.build_tree(X, y)
        
    def predict_sample(self, x: np.ndarray, node: Node) -> float:
        """
        Prediz o valor para uma única amostra.
        """
        if node.is_leaf():
            return node.value
        
        if x[node.feature_index] <= node.threshold:
            return self.predict_sample(x, node.left)
        else:
            return self.predict_sample(x, node.right)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Prediz os valores para um conjunto de amostras.
        """
        return np.array([self.predict_sample(x, self.root) for x in X])
    
    def print_tree(self, node: Node = None, depth: int = 0, prefix: str = "Root: "):
        """
        Imprime a estrutura da árvore de regressão.
        """
        if node is None:
            node = self.root
            
        if node.is_leaf():
            print(f"{'  ' * depth}{prefix}Valor: {node.value:.3f} "
                  f"(amostras: {node.samples}, MSE: {node.impurity:.3f})")
        else:
            feature_name = self.feature_names[node.feature_index]
            print(f"{'  ' * depth}{prefix}{feature_name} <= {node.threshold:.3f} "
                  f"(amostras: {node.samples}, MSE: {node.impurity:.3f})")
            
            self.print_tree(node.left, depth + 1, "├─ Sim: ")
            self.print_tree(node.right, depth + 1, "└─ Não: ")
