"""
Utility functions for heuristic search
"""

import random
from typing import List, Tuple, Optional

class GridGenerator:
    """Generate random grids for testing"""
    
    @staticmethod
    def generate_random_grid(rows: int, cols: int, 
                           obstacle_prob: float = 0.2,
                           ensure_path: bool = True) -> List[List[int]]:
        """
        Generate a random grid with obstacles
        
        Args:
            rows: Number of rows
            cols: Number of columns
            obstacle_prob: Probability of a cell being an obstacle (0-1)
            ensure_path: Whether to ensure a path exists from (0,0) to (rows-1, cols-1)
        
        Returns:
            2D grid
        """
        grid = [[0 for _ in range(cols)] for _ in range(rows)]
        
        # Add obstacles
        for r in range(rows):
            for c in range(cols):
                if random.random() < obstacle_prob:
                    grid[r][c] = 1
        
        # Ensure start and goal are free
        grid[0][0] = 0
        grid[rows-1][cols-1] = 0
        
        if ensure_path:
            # Simple BFS to check connectivity
            from collections import deque
            queue = deque([(0, 0)])
            visited = set([(0, 0)])
            
            while queue:
                r, c = queue.popleft()
                if (r, c) == (rows-1, cols-1):
                    break
                
                for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                    nr, nc = r + dr, c + dc
                    if (0 <= nr < rows and 0 <= nc < cols and 
                        grid[nr][nc] == 0 and (nr, nc) not in visited):
                        visited.add((nr, nc))
                        queue.append((nr, nc))
            
            # If no path, clear some obstacles
            if (rows-1, cols-1) not in visited:
                # Create a simple diagonal path
                for i in range(min(rows, cols)):
                    if i < rows and i < cols:
                        grid[i][i] = 0
        
        return grid
    
    @staticmethod
    def generate_maze(rows: int, cols: int) -> List[List[int]]:
        """
        Generate a maze using recursive backtracking
        
        Args:
            rows: Number of rows (must be odd)
            cols: Number of columns (must be odd)
        
        Returns:
            2D maze grid
        """
        # Ensure dimensions are odd
        if rows % 2 == 0:
            rows += 1
        if cols % 2 == 0:
            cols += 1
        
        # Initialize with walls
        maze = [[1 for _ in range(cols)] for _ in range(rows)]
        
        def carve(x: int, y: int):
            """Recursive backtracking maze generation"""
            maze[y][x] = 0
            
            # Randomize directions
            directions = [(0, 2), (2, 0), (0, -2), (-2, 0)]
            random.shuffle(directions)
            
            for dx, dy in directions:
                nx, ny = x + dx, y + dy
                
                if (0 <= nx < cols and 0 <= ny < rows and 
                    maze[ny][nx] == 1):
                    # Remove wall between current and next cell
                    maze[y + dy//2][x + dx//2] = 0
                    carve(nx, ny)
        
        # Start carving from (1, 1)
        carve(1, 1)
        
        # Ensure entrance and exit
        maze[0][1] = 0
        maze[rows-1][cols-2] = 0
        
        return maze

class PathAnalyzer:
    """Analyze and compare search results"""
    
    @staticmethod
    def print_comparison(results: dict):
        """Print comparison of multiple search results"""
        print("\n" + "="*80)
        print("SEARCH ALGORITHM COMPARISON")
        print("="*80)
        
        headers = ["Algorithm", "Success", "Path Length", "Cost", 
                  "Nodes Expanded", "Time (ms)", "Efficiency"]
        print(f"{headers[0]:<15} {headers[1]:<10} {headers[2]:<12} "
              f"{headers[3]:<10} {headers[4]:<15} {headers[5]:<12} {headers[6]:<10}")
        print("-"*80)
        
        for algo_name, result in results.items():
            efficiency = (result.nodes_expanded / max(1, len(result.path))) if result.success else 0
            print(f"{algo_name:<15} "
                  f"{str(result.success):<10} "
                  f"{len(result.path):<12} "
                  f"{result.cost:<10.2f} "
                  f"{result.nodes_expanded:<15} "
                  f"{result.time_taken*1000:<12.2f} "
                  f"{efficiency:<10.2f}")
        
        print("="*80)
    
    @staticmethod
    def get_statistics(results: dict) -> dict:
        """Calculate statistics from search results"""
        stats = {
            "total_algorithms": len(results),
            "successful_algorithms": sum(1 for r in results.values() if r.success),
            "fastest_algorithm": None,
            "most_efficient": None,
            "shortest_path": None
        }
        
        if results:
            # Find fastest algorithm
            fastest = min((r for r in results.values() if r.success), 
                         key=lambda x: x.time_taken, default=None)
            if fastest:
                stats["fastest_algorithm"] = fastest.algorithm.value
            
            # Find most efficient (nodes/path length)
            efficient = min((r for r in results.values() if r.success and len(r.path) > 0), 
                          key=lambda x: x.nodes_expanded/len(x.path), default=None)
            if efficient:
                stats["most_efficient"] = efficient.algorithm.value
            
            # Find shortest path
            shortest = min((r for r in results.values() if r.success), 
                          key=lambda x: len(x.path), default=None)
            if shortest:
                stats["shortest_path"] = shortest.algorithm.value
        
        return stats