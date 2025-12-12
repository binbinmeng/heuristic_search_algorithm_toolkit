"""
Heuristic Search Algorithms Implementation
Author: AI Assistant
Date: 2024
"""

import heapq
import math
from typing import List, Tuple, Dict, Set, Optional, Callable, Any
from dataclasses import dataclass, field
from enum import Enum
import time

class AlgorithmType(Enum):
    """Types of search algorithms"""
    ASTAR = "A* Search"
    IDASTAR = "IDA* Search"
    GREEDY_BFS = "Greedy Best-First Search"
    BEAM_SEARCH = "Beam Search"
    DIJKSTRA = "Dijkstra's Algorithm"
    BFS = "Breadth-First Search"
    DFS = "Depth-First Search"

@dataclass
class SearchResult:
    """Container for search algorithm results"""
    algorithm: AlgorithmType
    path: List[Tuple[int, int]]
    nodes_expanded: int
    time_taken: float
    cost: float
    success: bool
    metadata: Dict[str, Any] = field(default_factory=dict)

class HeuristicSearch:
    """
    Main class for heuristic search algorithms in grid-based environments
    """
    
    def __init__(self, grid: List[List[int]], 
                 allow_diagonal: bool = False,
                 verbose: bool = False):
        """
        Initialize the search environment
        
        Args:
            grid: 2D grid where 0=free, 1=obstacle
            allow_diagonal: Whether to allow diagonal movement
            verbose: Enable debug output
        """
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0]) if grid else 0
        self.allow_diagonal = allow_diagonal
        self.verbose = verbose
        
        # Movement directions
        if allow_diagonal:
            self.directions = [
                (0, 1), (1, 0), (0, -1), (-1, 0),    # Cardinal directions
                (1, 1), (-1, -1), (1, -1), (-1, 1)   # Diagonal directions
            ]
        else:
            self.directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        
        # Cost for different moves
        self.move_cost = 1.0
        self.diagonal_cost = math.sqrt(2) if allow_diagonal else 1.0
    
    def is_valid_position(self, position: Tuple[int, int]) -> bool:
        """Check if position is within grid bounds and not an obstacle"""
        row, col = position
        return (0 <= row < self.rows and 
                0 <= col < self.cols and 
                self.grid[row][col] == 0)
    
    def get_neighbors(self, position: Tuple[int, int]) -> List[Tuple[Tuple[int, int], float]]:
        """Get valid neighboring positions with their movement costs"""
        row, col = position
        neighbors = []
        
        for dr, dc in self.directions:
            new_pos = (row + dr, col + dc)
            if self.is_valid_position(new_pos):
                # Determine cost based on movement type
                if abs(dr) == 1 and abs(dc) == 1:
                    cost = self.diagonal_cost  # Diagonal move
                else:
                    cost = self.move_cost  # Cardinal move
                neighbors.append((new_pos, cost))
        
        return neighbors
    
    def reconstruct_path(self, came_from: Dict[Tuple[int, int], Tuple[int, int]], 
                        current: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Reconstruct path from start to current node"""
        path = []
        while current in came_from:
            path.append(current)
            current = came_from[current]
        path.append(current)  # Add start node
        return path[::-1]
    
    def a_star_search(self, start: Tuple[int, int], 
                     goal: Tuple[int, int],
                     heuristic_func: Optional[Callable] = None,
                     weight: float = 1.0) -> SearchResult:
        """
        A* search algorithm with customizable heuristic
        
        Args:
            start: Starting position (row, col)
            goal: Goal position (row, col)
            heuristic_func: Custom heuristic function (default: manhattan)
            weight: Weight for heuristic (1.0 = standard A*)
        
        Returns:
            SearchResult object with path and statistics
        """
        start_time = time.time()
        nodes_expanded = 0
        
        # Default heuristic if none provided
        if heuristic_func is None:
            heuristic_func = lambda a, b: abs(a[0]-b[0]) + abs(a[1]-b[1])
        
        # Initialize data structures
        open_set = []
        heapq.heappush(open_set, (0, start))
        
        came_from = {}
        g_score = {start: 0.0}
        f_score = {start: weight * heuristic_func(start, goal)}
        
        while open_set:
            _, current = heapq.heappop(open_set)
            nodes_expanded += 1
            
            if current == goal:
                path = self.reconstruct_path(came_from, current)
                total_time = time.time() - start_time
                return SearchResult(
                    algorithm=AlgorithmType.ASTAR,
                    path=path,
                    nodes_expanded=nodes_expanded,
                    time_taken=total_time,
                    cost=g_score[current],
                    success=True,
                    metadata={"heuristic_weight": weight}
                )
            
            for neighbor, move_cost in self.get_neighbors(current):
                tentative_g = g_score[current] + move_cost
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + weight * heuristic_func(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        total_time = time.time() - start_time
        return SearchResult(
            algorithm=AlgorithmType.ASTAR,
            path=[],
            nodes_expanded=nodes_expanded,
            time_taken=total_time,
            cost=float('inf'),
            success=False,
            metadata={"heuristic_weight": weight}
        )
    
    def greedy_best_first_search(self, start: Tuple[int, int],
                                goal: Tuple[int, int],
                                heuristic_func: Optional[Callable] = None) -> SearchResult:
        """
        Greedy Best-First Search algorithm
        
        Args:
            start: Starting position
            goal: Goal position
            heuristic_func: Custom heuristic function
        
        Returns:
            SearchResult object
        """
        start_time = time.time()
        nodes_expanded = 0
        
        if heuristic_func is None:
            heuristic_func = lambda a, b: abs(a[0]-b[0]) + abs(a[1]-b[1])
        
        open_set = []
        heapq.heappush(open_set, (heuristic_func(start, goal), start))
        
        came_from = {start: None}
        visited = {start}
        
        while open_set:
            _, current = heapq.heappop(open_set)
            nodes_expanded += 1
            
            if current == goal:
                path = self.reconstruct_path(came_from, current)
                total_time = time.time() - start_time
                return SearchResult(
                    algorithm=AlgorithmType.GREEDY_BFS,
                    path=path,
                    nodes_expanded=nodes_expanded,
                    time_taken=total_time,
                    cost=len(path) - 1 if path else 0,
                    success=True
                )
            
            for neighbor, _ in self.get_neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    came_from[neighbor] = current
                    priority = heuristic_func(neighbor, goal)
                    heapq.heappush(open_set, (priority, neighbor))
        
        total_time = time.time() - start_time
        return SearchResult(
            algorithm=AlgorithmType.GREEDY_BFS,
            path=[],
            nodes_expanded=nodes_expanded,
            time_taken=total_time,
            cost=float('inf'),
            success=False
        )
    
    def beam_search(self, start: Tuple[int, int],
                   goal: Tuple[int, int],
                   beam_width: int = 3,
                   heuristic_func: Optional[Callable] = None) -> SearchResult:
        """
        Beam Search algorithm
        
        Args:
            start: Starting position
            goal: Goal position
            beam_width: Number of nodes to keep at each level
            heuristic_func: Custom heuristic function
        
        Returns:
            SearchResult object
        """
        start_time = time.time()
        nodes_expanded = 0
        
        if heuristic_func is None:
            heuristic_func = lambda a, b: abs(a[0]-b[0]) + abs(a[1]-b[1])
        
        # Initialize beam with start node
        beam = [(heuristic_func(start, goal), [start])]
        
        while beam:
            next_level = []
            
            for _, path in beam:
                current = path[-1]
                nodes_expanded += 1
                
                if current == goal:
                    total_time = time.time() - start_time
                    return SearchResult(
                        algorithm=AlgorithmType.BEAM_SEARCH,
                        path=path,
                        nodes_expanded=nodes_expanded,
                        time_taken=total_time,
                        cost=len(path) - 1,
                        success=True,
                        metadata={"beam_width": beam_width}
                    )
                
                # Expand current node
                for neighbor, _ in self.get_neighbors(current):
                    if neighbor not in path:  # Avoid cycles
                        new_path = path + [neighbor]
                        heuristic_val = heuristic_func(neighbor, goal)
                        next_level.append((heuristic_val, new_path))
            
            # Sort by heuristic and keep only beam_width best
            next_level.sort(key=lambda x: x[0])
            beam = next_level[:beam_width]
            
            if not beam:
                break
        
        total_time = time.time() - start_time
        return SearchResult(
            algorithm=AlgorithmType.BEAM_SEARCH,
            path=[],
            nodes_expanded=nodes_expanded,
            time_taken=total_time,
            cost=float('inf'),
            success=False,
            metadata={"beam_width": beam_width}
        )
    
    def dijkstra_search(self, start: Tuple[int, int],
                       goal: Tuple[int, int]) -> SearchResult:
        """
        Dijkstra's algorithm (no heuristic)
        
        Args:
            start: Starting position
            goal: Goal position
        
        Returns:
            SearchResult object
        """
        start_time = time.time()
        nodes_expanded = 0
        
        # Priority queue for nodes to explore
        open_set = []
        heapq.heappush(open_set, (0, start))
        
        came_from = {}
        distance = {start: 0}
        
        while open_set:
            current_dist, current = heapq.heappop(open_set)
            nodes_expanded += 1
            
            # Skip if we found a better path already
            if current_dist > distance[current]:
                continue
            
            if current == goal:
                path = self.reconstruct_path(came_from, current)
                total_time = time.time() - start_time
                return SearchResult(
                    algorithm=AlgorithmType.DIJKSTRA,
                    path=path,
                    nodes_expanded=nodes_expanded,
                    time_taken=total_time,
                    cost=current_dist,
                    success=True
                )
            
            for neighbor, move_cost in self.get_neighbors(current):
                new_dist = current_dist + move_cost
                
                if neighbor not in distance or new_dist < distance[neighbor]:
                    distance[neighbor] = new_dist
                    came_from[neighbor] = current
                    heapq.heappush(open_set, (new_dist, neighbor))
        
        total_time = time.time() - start_time
        return SearchResult(
            algorithm=AlgorithmType.DIJKSTRA,
            path=[],
            nodes_expanded=nodes_expanded,
            time_taken=total_time,
            cost=float('inf'),
            success=False
        )
    
    def breadth_first_search(self, start: Tuple[int, int],
                            goal: Tuple[int, int]) -> SearchResult:
        """
        Breadth-First Search (no heuristic)
        
        Args:
            start: Starting position
            goal: Goal position
        
        Returns:
            SearchResult object
        """
        from collections import deque
        
        start_time = time.time()
        nodes_expanded = 0
        
        queue = deque([start])
        came_from = {start: None}
        visited = {start}
        
        while queue:
            current = queue.popleft()
            nodes_expanded += 1
            
            if current == goal:
                path = self.reconstruct_path(came_from, current)
                total_time = time.time() - start_time
                return SearchResult(
                    algorithm=AlgorithmType.BFS,
                    path=path,
                    nodes_expanded=nodes_expanded,
                    time_taken=total_time,
                    cost=len(path) - 1,
                    success=True
                )
            
            for neighbor, _ in self.get_neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    came_from[neighbor] = current
                    queue.append(neighbor)
        
        total_time = time.time() - start_time
        return SearchResult(
            algorithm=AlgorithmType.BFS,
            path=[],
            nodes_expanded=nodes_expanded,
            time_taken=total_time,
            cost=float('inf'),
            success=False
        )
    
    def iterative_deepening_astar(self, start: Tuple[int, int],
                                 goal: Tuple[int, int],
                                 heuristic_func: Optional[Callable] = None,
                                 max_depth: int = 1000) -> SearchResult:
        """
        Iterative Deepening A* Search
        
        Args:
            start: Starting position
            goal: Goal position
            heuristic_func: Custom heuristic function
            max_depth: Maximum search depth
        
        Returns:
            SearchResult object
        """
        start_time = time.time()
        nodes_expanded = 0
        
        if heuristic_func is None:
            heuristic_func = lambda a, b: abs(a[0]-b[0]) + abs(a[1]-b[1])
        
        def depth_limited_search(current, g_cost, bound, path, visited):
            nonlocal nodes_expanded
            nodes_expanded += 1
            
            f_cost = g_cost + heuristic_func(current, goal)
            
            if f_cost > bound:
                return f_cost, False, None
            
            if current == goal:
                return f_cost, True, path + [current]
            
            min_bound = float('inf')
            
            for neighbor, move_cost in self.get_neighbors(current):
                if neighbor in visited:
                    continue
                
                visited.add(neighbor)
                next_bound, found, result_path = depth_limited_search(
                    neighbor, g_cost + move_cost, bound, path + [current], visited
                )
                visited.remove(neighbor)
                
                if found:
                    return next_bound, True, result_path
                
                if next_bound < min_bound:
                    min_bound = next_bound
            
            return min_bound, False, None
        
        bound = heuristic_func(start, goal)
        visited = {start}
        
        while True:
            next_bound, found, path = depth_limited_search(
                start, 0, bound, [], visited
            )
            
            if found:
                total_time = time.time() - start_time
                return SearchResult(
                    algorithm=AlgorithmType.IDASTAR,
                    path=path,
                    nodes_expanded=nodes_expanded,
                    time_taken=total_time,
                    cost=len(path) - 1,
                    success=True,
                    metadata={"max_depth": max_depth}
                )
            
            if next_bound == float('inf') or next_bound > max_depth:
                break
            
            bound = next_bound
        
        total_time = time.time() - start_time
        return SearchResult(
            algorithm=AlgorithmType.IDASTAR,
            path=[],
            nodes_expanded=nodes_expanded,
            time_taken=total_time,
            cost=float('inf'),
            success=False,
            metadata={"max_depth": max_depth}
        )
    
    def compare_algorithms(self, start: Tuple[int, int], 
                          goal: Tuple[int, int],
                          algorithms: List[str] = None) -> Dict[str, SearchResult]:
        """
        Compare multiple search algorithms
        
        Args:
            start: Starting position
            goal: Goal position
            algorithms: List of algorithm names to compare
        
        Returns:
            Dictionary of algorithm names to SearchResults
        """
        if algorithms is None:
            algorithms = ["astar", "greedy", "dijkstra", "bfs", "beam", "idastar"]
        
        results = {}
        
        for algo in algorithms:
            algo_lower = algo.lower()
            
            try:
                if algo_lower == "astar":
                    result = self.a_star_search(start, goal)
                elif algo_lower == "greedy":
                    result = self.greedy_best_first_search(start, goal)
                elif algo_lower == "dijkstra":
                    result = self.dijkstra_search(start, goal)
                elif algo_lower == "bfs":
                    result = self.breadth_first_search(start, goal)
                elif algo_lower == "beam":
                    result = self.beam_search(start, goal, beam_width=3)
                elif algo_lower == "idastar":
                    result = self.iterative_deepening_astar(start, goal)
                else:
                    continue
                
                results[algo] = result
                
            except Exception as e:
                print(f"Error running {algo}: {e}")
                continue
        
        return results