"""
Main demonstration script for Heuristic Search Algorithms Toolkit
"""

import sys
import os

# Add the parent directory to the path to import the package
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms import HeuristicSearch 
from heuristics import  HeuristicFunctions
from utils import  GridGenerator
from utils import  PathAnalyzer
from visualization import  SearchVisualizer

def demonstrate_basic_usage():
    """Demonstrate basic usage of the toolkit"""
    print("="*80)
    print("HEURISTIC SEARCH ALGORITHMS TOOLKIT - DEMONSTRATION")
    print("="*80)
    
    # Create a sample grid
    grid = [
        [0, 0, 0, 0, 1, 0, 0, 0],
        [0, 1, 1, 0, 1, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 1, 0],
        [0, 1, 0, 1, 1, 0, 1, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0]
    ]
    
    # Define start and goal positions
    start = (0, 0)
    goal = (6, 7)
    
    # Create search instance
    print("\n1. Creating search environment...")
    print(f"   Grid size: {len(grid)}x{len(grid[0])}")
    print(f"   Start position: {start}")
    print(f"   Goal position: {goal}")
    
    search = HeuristicSearch(grid, allow_diagonal=False, verbose=True)
    
    # Test A* algorithm
    print("\n2. Running A* Search...")
    result_astar = search.a_star_search(start, goal)
    
    print(f"   Success: {result_astar.success}")
    print(f"   Path length: {len(result_astar.path)}")
    print(f"   Cost: {result_astar.cost:.2f}")
    print(f"   Nodes expanded: {result_astar.nodes_expanded}")
    print(f"   Time taken: {result_astar.time_taken*1000:.2f} ms")
    
    # Test Greedy BFS
    print("\n3. Running Greedy Best-First Search...")
    result_greedy = search.greedy_best_first_search(start, goal)
    print(f"   Success: {result_greedy.success}")
    print(f"   Path length: {len(result_greedy.path)}")
    
    # Test Dijkstra
    print("\n4. Running Dijkstra's Algorithm...")
    result_dijkstra = search.dijkstra_search(start, goal)
    print(f"   Success: {result_dijkstra.success}")
    print(f"   Path length: {len(result_dijkstra.path)}")
    
    return search, start, goal, grid

def demonstrate_comparison():
    """Demonstrate algorithm comparison"""
    print("\n" + "="*80)
    print("ALGORITHM COMPARISON DEMONSTRATION")
    print("="*80)
    
    # Generate a random grid
    grid = GridGenerator.generate_random_grid(
        rows=10, 
        cols=15, 
        obstacle_prob=0.25,
        ensure_path=True
    )
    
    start = (0, 0)
    goal = (9, 14)
    
    # Create search instance
    search = HeuristicSearch(grid, allow_diagonal=True)
    
    # Compare multiple algorithms
    print("\nComparing search algorithms...")
    results = search.compare_algorithms(
        start=start,
        goal=goal,
        algorithms=["astar", "greedy", "dijkstra", "bfs", "beam", "idastar"]
    )
    
    # Print comparison
    PathAnalyzer.print_comparison(results)
    
    # Get statistics
    stats = PathAnalyzer.get_statistics(results)
    print("\nStatistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Visualize A* result
    if "astar" in results and results["astar"].success:
        print("\nCreating visualization for A* search...")
        visualizer = SearchVisualizer(grid)
        visualizer.create_visualization(
            path=results["astar"].path,
            start=start,
            goal=goal,
            title="A* Search Result"
        )
        visualizer.show()
    
    return results, grid, start, goal

def demonstrate_heuristic_functions():
    """Demonstrate different heuristic functions"""
    print("\n" + "="*80)
    print("HEURISTIC FUNCTION COMPARISON")
    print("="*80)
    
    # Create a simple grid
    grid = [
        [0, 0, 0, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 1, 0, 1, 0],
        [0, 0, 0, 0, 0]
    ]
    
    start = (0, 0)
    goal = (4, 4)
    
    search = HeuristicSearch(grid, allow_diagonal=True)
    
    # Test different heuristics with A*
    heuristics = ['manhattan', 'euclidean', 'chebyshev', 'octile', 'diagonal']
    
    print("\nComparing heuristic functions with A* search:")
    print(f"Start: {start}, Goal: {goal}")
    print("-"*60)
    
    results = {}
    for h_name in heuristics:
        heuristic_func = HeuristicFunctions.get_heuristic(h_name)
        result = search.a_star_search(start, goal, heuristic_func=heuristic_func)
        results[h_name] = result
        
        print(f"\n{h_name.upper():<12}:")
        print(f"  Success: {result.success}")
        print(f"  Path length: {len(result.path)}")
        print(f"  Cost: {result.cost:.2f}")
        print(f"  Nodes expanded: {result.nodes_expanded}")
        print(f"  Time: {result.time_taken*1000:.2f} ms")
    
    # Compare path lengths
    print("\n" + "-"*60)
    print("SUMMARY:")
    for h_name, result in results.items():
        if result.success:
            print(f"{h_name:<12}: Path length = {len(result.path)}, "
                  f"Cost = {result.cost:.2f}")
        else:
            print(f"{h_name:<12}: No path found")

def demonstrate_maze_solving():
    """Demonstrate maze generation and solving"""
    print("\n" + "="*80)
    print("MAZE GENERATION AND SOLVING")
    print("="*80)
    
    # Generate a maze
    print("\nGenerating maze (21x21)...")
    maze = GridGenerator.generate_maze(21, 21)
    
    start = (0, 1)  # Maze entrance
    goal = (20, 19)  # Maze exit
    
    print(f"Start: {start}, Goal: {goal}")
    
    # Create search instance
    search = HeuristicSearch(maze, allow_diagonal=False)
    
    # Solve with A*
    print("\nSolving maze with A*...")
    result = search.a_star_search(start, goal)
    
    if result.success:
        print(f"✓ Maze solved!")
        print(f"  Path length: {len(result.path)}")
        print(f"  Nodes expanded: {result.nodes_expanded}")
        
        # Visualize
        visualizer = SearchVisualizer(maze)
        visualizer.create_visualization(
            path=result.path,
            start=start,
            goal=goal,
            title="Maze Solving with A*"
        )
        visualizer.show()
    else:
        print("✗ Could not solve maze")

def demonstrate_custom_heuristic():
    """Demonstrate creating and using custom heuristic"""
    print("\n" + "="*80)
    print("CUSTOM HEURISTIC FUNCTION DEMONSTRATION")
    print("="*80)
    
    # Create a grid with obstacles
    grid = [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0]
    ]
    
    start = (0, 0)
    goal = (4, 6)
    
    search = HeuristicSearch(grid, allow_diagonal=False)
    
    # Define custom heuristic that prefers certain regions
    def custom_heuristic(pos1, pos2):
        """Custom heuristic that adds penalty for being near obstacles"""
        base_distance = abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
        
        # Add penalty if near obstacles (simple example)
        penalty = 0
        for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nr, nc = pos1[0] + dr, pos1[1] + dc
            if (0 <= nr < len(grid) and 0 <= nc < len(grid[0]) and 
                grid[nr][nc] == 1):
                penalty += 0.5
        
        return base_distance + penalty
    
    print("\nUsing custom heuristic with obstacle avoidance...")
    result = search.a_star_search(start, goal, heuristic_func=custom_heuristic)
    
    if result.success:
        print(f"✓ Path found with custom heuristic!")
        print(f"  Path length: {len(result.path)}")
        print(f"  Cost: {result.cost:.2f}")
        
        # Compare with standard Manhattan
        standard_result = search.a_star_search(start, goal)
        print(f"\nFor comparison, standard A* (Manhattan):")
        print(f"  Path length: {len(standard_result.path)}")
        print(f"  Cost: {standard_result.cost:.2f}")
        
        # Visualize both
        visualizer = SearchVisualizer(grid)
        visualizer.create_visualization(
            path=result.path,
            start=start,
            goal=goal,
            title="A* with Custom Heuristic"
        )
        visualizer.show()
    else:
        print("✗ No path found")

def main():
    """Main demonstration function"""
    print("\n" + "="*80)
    print("HEURISTIC SEARCH ALGORITHMS TOOLKIT")
    print("="*80)
    print("\nThis toolkit provides implementations of various heuristic")
    print("search algorithms for pathfinding in grid-based environments.")
    
    while True:
        print("\n" + "="*80)
        print("DEMONSTRATION MENU")
        print("="*80)
        print("1. Basic Algorithm Usage")
        print("2. Algorithm Comparison")
        print("3. Heuristic Function Comparison")
        print("4. Maze Generation and Solving")
        print("5. Custom Heuristic Demonstration")
        print("6. Run All Demonstrations")
        print("0. Exit")
        
        choice = input("\nEnter your choice (0-6): ").strip()
        
        if choice == "1":
            demonstrate_basic_usage()
        elif choice == "2":
            demonstrate_comparison()
        elif choice == "3":
            demonstrate_heuristic_functions()
        elif choice == "4":
            demonstrate_maze_solving()
        elif choice == "5":
            demonstrate_custom_heuristic()
        elif choice == "6":
            demonstrate_basic_usage()
            demonstrate_comparison()
            demonstrate_heuristic_functions()
            demonstrate_maze_solving()
            demonstrate_custom_heuristic()
        elif choice == "0":
            print("\nThank you for using the Heuristic Search Algorithms Toolkit!")
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please try again.")
        
        input("\nPress Enter to continue...")

if __name__ == "__main__":
    main()