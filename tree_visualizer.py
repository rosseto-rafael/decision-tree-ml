"""
Visualizador Avançado para Decision Trees
========================================

Este módulo fornece funcionalidades avançadas de visualização para
as árvores de decisão implementadas, incluindo diagramas em árvore
e análise das divisões.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from typing import Tuple, List, Optional
from decision_tree import Node, DecisionTreeClassifier, DecisionTreeRegressor


class TreeVisualizer:
    """
    Classe para visualização avançada de árvores de decisão.
    """
    
    def __init__(self, tree_model):
        """
        Inicializa o visualizador com um modelo de árvore.
        
        Args:
            tree_model: Instância de DecisionTreeClassifier ou DecisionTreeRegressor
        """
        self.tree = tree_model
        self.is_classifier = isinstance(tree_model, DecisionTreeClassifier)
        
    def plot_tree(self, figsize: Tuple[int, int] = (15, 10), 
                  save_path: Optional[str] = None):
        """
        Cria uma visualização gráfica da árvore de decisão.
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # Calcula posições dos nós
        positions = self._calculate_positions(self.tree.root)
        
        # Desenha a árvore
        self._draw_tree(ax, self.tree.root, positions)
        
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect('equal')
        ax.axis('off')
        
        title = "Decision Tree Classifier" if self.is_classifier else "Decision Tree Regressor"
        plt.title(title, fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Árvore salva em: {save_path}")
        
        plt.show()
    
    def _calculate_positions(self, node: Node, x: float = 0, y: float = 0, 
                           level: int = 0, positions: dict = None) -> dict:
        """
        Calcula as posições dos nós na visualização.
        """
        if positions is None:
            positions = {}
        
        positions[id(node)] = (x, y)
        
        if not node.is_leaf():
            # Calcula a largura baseada no nível
            width = 0.8 / (2 ** level)
            
            # Posiciona filhos
            self._calculate_positions(node.left, x - width, y - 0.2, 
                                    level + 1, positions)
            self._calculate_positions(node.right, x + width, y - 0.2, 
                                    level + 1, positions)
        
        return positions
    
    def _draw_tree(self, ax, node: Node, positions: dict):
        """
        Desenha recursivamente os nós da árvore.
        """
        x, y = positions[id(node)]
        
        if node.is_leaf():
            self._draw_leaf(ax, node, x, y)
        else:
            self._draw_internal_node(ax, node, x, y)
            
            # Desenha conexões com filhos
            left_x, left_y = positions[id(node.left)]
            right_x, right_y = positions[id(node.right)]
            
            # Linha para filho esquerdo (Sim)
            ax.plot([x, left_x], [y - 0.05, left_y + 0.05], 'k-', linewidth=2)
            ax.text((x + left_x) / 2 - 0.05, (y + left_y) / 2, 'Sim', 
                   fontsize=10, ha='center', color='green', fontweight='bold')
            
            # Linha para filho direito (Não)
            ax.plot([x, right_x], [y - 0.05, right_y + 0.05], 'k-', linewidth=2)
            ax.text((x + right_x) / 2 + 0.05, (y + right_y) / 2, 'Não', 
                   fontsize=10, ha='center', color='red', fontweight='bold')
            
            # Desenha filhos recursivamente
            self._draw_tree(ax, node.left, positions)
            self._draw_tree(ax, node.right, positions)
    
    def _draw_internal_node(self, ax, node: Node, x: float, y: float):
        """
        Desenha um nó interno da árvore.
        """
        # Caixa do nó
        box = FancyBboxPatch(
            (x - 0.08, y - 0.04), 0.16, 0.08,
            boxstyle="round,pad=0.01",
            facecolor='lightblue',
            edgecolor='navy',
            linewidth=2
        )
        ax.add_patch(box)
        
        # Texto da condição
        feature_name = self.tree.feature_names[node.feature_index]
        condition = f"{feature_name} ≤ {node.threshold:.2f}"
        ax.text(x, y + 0.01, condition, ha='center', va='center', 
               fontsize=9, fontweight='bold')
        
        # Informações adicionais
        impurity_name = "Entropia" if self.is_classifier else "MSE"
        info = f"n={node.samples}\n{impurity_name}={node.impurity:.3f}"
        ax.text(x, y - 0.02, info, ha='center', va='center', 
               fontsize=7, color='darkblue')
    
    def _draw_leaf(self, ax, node: Node, x: float, y: float):
        """
        Desenha uma folha da árvore.
        """
        # Caixa da folha
        box = FancyBboxPatch(
            (x - 0.06, y - 0.04), 0.12, 0.08,
            boxstyle="round,pad=0.01",
            facecolor='lightgreen',
            edgecolor='darkgreen',
            linewidth=2
        )
        ax.add_patch(box)
        
        # Valor da predição
        if self.is_classifier:
            value_text = f"Classe: {node.value}"
            impurity_name = "Entropia"
        else:
            value_text = f"Valor: {node.value:.2f}"
            impurity_name = "MSE"
        
        ax.text(x, y + 0.01, value_text, ha='center', va='center', 
               fontsize=9, fontweight='bold', color='darkgreen')
        
        # Informações da folha
        info = f"n={node.samples}\n{impurity_name}={node.impurity:.3f}"
        ax.text(x, y - 0.02, info, ha='center', va='center', 
               fontsize=7, color='darkgreen')
    
    def plot_feature_importance(self, figsize: Tuple[int, int] = (10, 6)):
        """
        Calcula e plota a importância das features.
        """
        importance = self._calculate_feature_importance()
        
        plt.figure(figsize=figsize)
        
        features = self.tree.feature_names
        indices = np.argsort(importance)[::-1]
        
        plt.bar(range(len(importance)), importance[indices])
        plt.xticks(range(len(importance)), [features[i] for i in indices], rotation=45)
        plt.ylabel('Importância')
        plt.title('Importância das Features na Decision Tree')
        plt.tight_layout()
        plt.show()
        
        # Imprime os valores
        print("\nImportância das Features:")
        for i in indices:
            print(f"{features[i]}: {importance[i]:.4f}")
    
    def _calculate_feature_importance(self) -> np.ndarray:
        """
        Calcula a importância das features baseada na redução de impureza.
        """
        n_features = len(self.tree.feature_names)
        importance = np.zeros(n_features)
        
        def traverse(node):
            if not node.is_leaf():
                # Calcula a redução de impureza
                total_samples = node.samples
                left_samples = node.left.samples
                right_samples = node.right.samples
                
                reduction = (node.impurity - 
                           (left_samples / total_samples) * node.left.impurity -
                           (right_samples / total_samples) * node.right.impurity)
                
                importance[node.feature_index] += reduction * total_samples
                
                traverse(node.left)
                traverse(node.right)
        
        traverse(self.tree.root)
        
        # Normaliza
        if importance.sum() > 0:
            importance = importance / importance.sum()
        
        return importance
    
    def analyze_tree_structure(self):
        """
        Analisa e exibe estatísticas da estrutura da árvore.
        """
        stats = self._get_tree_stats(self.tree.root)
        
        print("=" * 50)
        print("ANÁLISE DA ESTRUTURA DA ÁRVORE")
        print("=" * 50)
        print(f"Profundidade: {stats['depth']}")
        print(f"Número total de nós: {stats['total_nodes']}")
        print(f"Número de folhas: {stats['leaves']}")
        print(f"Número de nós internos: {stats['internal_nodes']}")
        print(f"Fator de ramificação médio: {stats['avg_branching']:.2f}")
        
        # Distribuição por profundidade
        print(f"\nDistribuição de nós por nível:")
        for level, count in enumerate(stats['nodes_per_level']):
            if count > 0:
                print(f"  Nível {level}: {count} nós")
        
        # Análise das divisões
        print(f"\nAnálise das divisões:")
        feature_usage = stats['feature_usage']
        for i, feature in enumerate(self.tree.feature_names):
            if feature_usage[i] > 0:
                print(f"  {feature}: usado {feature_usage[i]} vez(es)")
    
    def _get_tree_stats(self, node: Node, level: int = 0, stats: dict = None) -> dict:
        """
        Coleta estatísticas recursivamente da árvore.
        """
        if stats is None:
            stats = {
                'depth': 0,
                'total_nodes': 0,
                'leaves': 0,
                'internal_nodes': 0,
                'nodes_per_level': [],
                'feature_usage': np.zeros(len(self.tree.feature_names))
            }
        
        # Atualiza contadores
        stats['total_nodes'] += 1
        stats['depth'] = max(stats['depth'], level)
        
        # Garante que temos espaço para este nível
        while len(stats['nodes_per_level']) <= level:
            stats['nodes_per_level'].append(0)
        stats['nodes_per_level'][level] += 1
        
        if node.is_leaf():
            stats['leaves'] += 1
        else:
            stats['internal_nodes'] += 1
            stats['feature_usage'][node.feature_index] += 1
            
            # Recursão para filhos
            self._get_tree_stats(node.left, level + 1, stats)
            self._get_tree_stats(node.right, level + 1, stats)
        
        # Calcula fator de ramificação médio
        if stats['internal_nodes'] > 0:
            stats['avg_branching'] = stats['leaves'] / stats['internal_nodes']
        else:
            stats['avg_branching'] = 0
        
        return stats


def exemplo_visualizacao():
    """
    Exemplo de uso do visualizador de árvores.
    """
    print("=" * 50)
    print("EXEMPLO DE VISUALIZAÇÃO AVANÇADA")
    print("=" * 50)
    
    # Cria dataset simples
    np.random.seed(42)
    X = np.random.randn(100, 3)
    y = (X[:, 0] + X[:, 1] - X[:, 2] > 0).astype(int)
    
    # Treina o modelo
    clf = DecisionTreeClassifier(max_depth=4, min_samples_split=5)
    clf.fit(X, y, feature_names=['Feature_A', 'Feature_B', 'Feature_C'])
    
    # Cria o visualizador
    visualizer = TreeVisualizer(clf)
    
    # Análise da estrutura
    visualizer.analyze_tree_structure()
    
    # Importância das features
    visualizer.plot_feature_importance()
    
    # Visualização da árvore (comentado para não abrir janelas automaticamente)
    # visualizer.plot_tree(save_path='arvore_visualizada.png')
    
    print("\nPara visualizar a árvore graficamente, descomente a linha:")
    print("visualizer.plot_tree(save_path='arvore_visualizada.png')")


if __name__ == "__main__":
    exemplo_visualizacao()
