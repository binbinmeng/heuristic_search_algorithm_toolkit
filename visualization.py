"""
Visualization utilities for search algorithms
"""

from typing import List, Tuple, Optional, Set
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

class SearchVisualizer:
    """Visualize search grids and paths"""
    
    def __init__(self, grid: List[List[int]]):
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0]) if grid else 0
        self.fig, self.ax = None, None
    
    def create_visualization(self, path: Optional[List[Tuple[int, int]]] = None,
                           start: Optional[Tuple[int, int]] = None,
                           goal: Optional[Tuple[int, int]] = None,
                           explored: Optional[Set[Tuple[int, int]]] = None,
                           title: str = "Search Visualization"):
        """
        Create a visualization of the grid and path
        
        Args:
            path: List of positions in the path
            start: Starting position
            goal: Goal position
            explored: Set of explored positions
            title: Plot title
        """
        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        
        # Create grid visualization
        grid_array = np.array(self.grid)
        
        # Create a colormap: 0=white, 1=black, 2=path, 3=explored, 4=start, 5=goal
        cmap = plt.cm.get_cmap('tab20c', 6)
        
        # Start with base grid
        vis_grid = grid_array.copy()
        
        # Mark explored cells
        if explored:
            for r, c in explored:
                if vis_grid[r, c] == 0:  # Only mark free cells
                    vis_grid[r, c] = 3
        
        # Mark path
        if path:
            for r, c in path:
                if vis_grid[r, c] in [0, 3]:  # Overwrite free or explored
                    vis_grid[r, c] = 2
        
        # Mark start and goal
        if start:
            vis_grid[start[0], start[1]] = 4
        if goal:
            vis_grid[goal[0], goal[1]] = 5
        
        # Display grid
        self.ax.imshow(vis_grid, cmap=cmap, vmin=0, vmax=5)
        
        # Add grid lines
        self.ax.set_xticks(np.arange(-0.5, self.cols, 1), minor=True)
        self.ax.set_yticks(np.arange(-0.5, self.rows, 1), minor=True)
        self.ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)
        
        # Add labels
        self.ax.set_xticks(np.arange(self.cols))
        self.ax.set_yticks(np.arange(self.rows))
        self.ax.set_xticklabels(np.arange(self.cols))
        self.ax.set_yticklabels(np.arange(self.rows))
        
        # Create legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=cmap(0), edgecolor='black', label='Free Space'),
            Patch(facecolor=cmap(1), edgecolor='black', label='Obstacle'),
            Patch(facecolor=cmap(3), edgecolor='black', label='Explored'),
            Patch(facecolor=cmap(2), edgecolor='black', label='Path'),
            Patch(facecolor=cmap(4), edgecolor='black', label='Start'),
            Patch(facecolor=cmap(5), edgecolor='black', label='Goal')
        ]
        
        self.ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.35, 1))
        
        self.ax.set_title(title, fontsize=14, fontweight='bold')
        self.ax.set_xlabel('Column', fontsize=12)
        self.ax.set_ylabel('Row', fontsize=12)
        
        plt.tight_layout()
    
    def show(self):
        """Display the visualization"""
        if self.fig:
            plt.show()
    
    def save(self, filename: str, dpi: int = 300):
        """Save visualization to file"""
        if self.fig:
            plt.savefig(filename, dpi=dpi, bbox_inches='tight')
            print(f"Visualization saved to {filename}")
    
    @staticmethod
    def plot_comparison(results: dict):
        """Create comparison plots for multiple algorithms"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        algorithms = list(results.keys())
        success_rates = [1 if r.success else 0 for r in results.values()]
        path_lengths = [len(r.path) if r.success else 0 for r in results.values()]
        nodes_expanded = [r.nodes_expanded for r in results.values()]
        times = [r.time_taken * 1000 for r in results.values()]  # Convert to ms
        
        # Plot 1: Success comparison
        axes[0, 0].bar(algorithms, success_rates, color=['green' if s else 'red' for s in success_rates])
        axes[0, 0].set_title('Success Comparison', fontweight='bold')
        axes[0, 0].set_ylabel('Success (1=Yes, 0=No)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Plot 2: Path length comparison
        bars = axes[0, 1].bar(algorithms, path_lengths)
        for bar, algo in zip(bars, algorithms):
            if results[algo].success:
                bar.set_color('blue')
            else:
                bar.set_color('gray')
        axes[0, 1].set_title('Path Length Comparison', fontweight='bold')
        axes[0, 1].set_ylabel('Path Length')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot 3: Nodes expanded
        axes[1, 0].bar(algorithms, nodes_expanded)
        axes[1, 0].set_title('Nodes Expanded', fontweight='bold')
        axes[1, 0].set_ylabel('Number of Nodes')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Plot 4: Execution time
        bars = axes[1, 1].bar(algorithms, times)
        for bar, time_val in zip(bars, times):
            bar.set_color('orange' if time_val < 10 else 'red')
        axes[1, 1].set_title('Execution Time', fontweight='bold')
        axes[1, 1].set_ylabel('Time (ms)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.suptitle('Algorithm Performance Comparison', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()