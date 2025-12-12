"""
Heuristic Functions for Search Algorithms
"""

import math
from typing import Tuple, Callable

class HeuristicFunctions:
    """Collection of heuristic functions for search algorithms"""
    
    @staticmethod
    def manhattan(start: Tuple[int, int], goal: Tuple[int, int]) -> int:
        """Manhattan distance heuristic (4-direction movement)"""
        return abs(start[0] - goal[0]) + abs(start[1] - goal[1])
    
    @staticmethod
    def euclidean(start: Tuple[int, int], goal: Tuple[int, int]) -> float:
        """Euclidean distance heuristic"""
        return math.sqrt((start[0] - goal[0])**2 + (start[1] - goal[1])**2)
    
    @staticmethod
    def chebyshev(start: Tuple[int, int], goal: Tuple[int, int]) -> int:
        """Chebyshev distance heuristic (8-direction movement)"""
        return max(abs(start[0] - goal[0]), abs(start[1] - goal[1]))
    
    @staticmethod
    def octile(start: Tuple[int, int], goal: Tuple[int, int]) -> float:
        """Octile distance heuristic (diagonal movement with sqrt(2) cost)"""
        dx = abs(start[0] - goal[0])
        dy = abs(start[1] - goal[1])
        return (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy)
    
    @staticmethod
    def zero(start: Tuple[int, int], goal: Tuple[int, int]) -> int:
        """Zero heuristic (turns A* into Dijkstra)"""
        return 0
    
    @staticmethod
    def diagonal(start: Tuple[int, int], goal: Tuple[int, int]) -> float:
        """Diagonal distance heuristic"""
        dx = abs(start[0] - goal[0])
        dy = abs(start[1] - goal[1])
        return dx + dy + (math.sqrt(2) - 2) * min(dx, dy)
    
    @staticmethod
    def weighted_manhattan(start: Tuple[int, int], goal: Tuple[int, int], 
                          weight: float = 1.0) -> float:
        """Weighted Manhattan distance"""
        return weight * (abs(start[0] - goal[0]) + abs(start[1] - goal[1]))
    
    @staticmethod
    def get_heuristic(name: str) -> Callable:
        """Get heuristic function by name"""
        heuristics = {
            'manhattan': HeuristicFunctions.manhattan,
            'euclidean': HeuristicFunctions.euclidean,
            'chebyshev': HeuristicFunctions.chebyshev,
            'octile': HeuristicFunctions.octile,
            'zero': HeuristicFunctions.zero,
            'diagonal': HeuristicFunctions.diagonal
        }
        
        return heuristics.get(name.lower(), HeuristicFunctions.manhattan)