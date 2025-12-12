"""
Heuristic Search Algorithms Toolkit

A comprehensive Python package for heuristic search algorithms
including A*, Dijkstra, Greedy BFS, Beam Search, and more.
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"
__email__ = ""

# Import main classes
from .algorithms import HeuristicSearch, SearchResult, AlgorithmType
from .heuristics import HeuristicFunctions
from .utils import GridGenerator, PathAnalyzer
from .visualization import SearchVisualizer

__all__ = [
    'HeuristicSearch',
    'SearchResult',
    'AlgorithmType',
    'HeuristicFunctions',
    'GridGenerator',
    'PathAnalyzer',
    'SearchVisualizer'
]