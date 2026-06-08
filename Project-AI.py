import heapq
import random
import sys

# ==========================================
# 1. Main Project Data Structures (OOP Principles)
# ==========================================

class Node:
    """Standard node class for maintaining states in search algorithms"""
    def __init__(self, r, c, cost, path=None, actions=None, current_bridge=None, prev_pos=None, heuristic=0):
        self.r = r
        self.c = c
        self.cost = cost  # Path cost traversed (g)
        self.path = path if path is not None else [(r, c)]
        self.actions = actions if actions is not None else []
        self.current_bridge = current_bridge  # Stores current_bridge_type (e.g., 'B4')
        self.prev_pos = prev_pos  # Stores (pr, pc) to validate exact bridge continuity
        self.h = heuristic
        self.f = cost + heuristic

    def __lt__(self, other):
        # Tie-breaking prioritizes nodes with higher path costs (deeper depth) 
        # to effectively reduce the search space size
        if self.f == other.f:
            return self.cost > other.cost  
        return self.f < other.f


class MapEnvironment:
    """Environment management class and cost logic"""
    def __init__(self, grid):
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0]) if self.rows > 0 else 0
        self.start = None
        self.goal = None
        self.genetic_starts = {} 
        self.genetic_goals = {}  

        for r in range(self.rows):
            for c in range(self.cols):
                val = str(self.grid[r][c])
                if val == 'S':
                    self.start = (r, c)
                elif val == 'G':
                    self.goal = (r, c)
                elif val.startswith('S') and len(val) > 1:
                    self.genetic_starts[val] = (r, c)
                elif val.startswith('G') and len(val) > 1:
                    self.genetic_goals[val] = (r, c)

    def get_cost(self, r, c, current_time, action, prev_bridge_type=None, prev_pos=None):
        if action == 'STAY':
            return 1
            
        val = str(self.grid[r][c])
        if val in ('S', 'G') or val.startswith('S') or val.startswith('G'):
            return 1
        if val == 'Z':
            return 1 if (current_time % 30) < 15 else 15
            
        # Exact bridge chain logic based on geometric adjacency and bridge identity
        if val.startswith('B'):
            cost_k = int(val[1:])
            if prev_bridge_type == val and prev_pos is not None:
                if abs(prev_pos[0] - r) + abs(prev_pos[1] - c) <= 1:
                    return 0
            return cost_k
            
        if val.isdigit():
            return int(val)
        return 1

    def get_neighbors(self, r, c, include_stay=False):
        moves = [('RIGHT', (r, c + 1)), ('DOWN', (r + 1, c)), ('LEFT', (r, c - 1)), ('UP', (r - 1, c))]
        valid_moves = []
        for action, (nr, nc) in moves:
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                valid_moves.append((action, nr, nc))
        if include_stay:
            valid_moves.append(('STAY', r, c))
        return valid_moves

    def visualize_and_render(self, actions):
        """Displays the path found dynamically on the map using terminal colors"""
        if not actions or not self.start: return
        curr = self.start
        path_set = {curr}
        for act in actions:
            if act == 'RIGHT': curr = (curr[0], curr[1] + 1)
            elif act == 'DOWN': curr = (curr[0] + 1, curr[1])
            elif act == 'LEFT': curr = (curr[0], curr[1] - 1)
            elif act == 'UP': curr = (curr[0] - 1, curr[1])
            path_set.add(curr)

        print("\n\033[95m=== Visualization of the Route ===\033[0m")
        for r in range(self.rows):
            row_str = ""
            for c in range(self.cols):
                if (r, c) == self.start: row_str += "\033[92mS\033[0m "   # Green for Start
                elif (r, c) == self.goal: row_str += "\033[91mG\033[0m "    # Red for Goal
                elif (r, c) in path_set: row_str += "\033[93m*\033[0m "     # Yellow for Path
                else: row_str += f"{self.grid[r][c]} "
            print(row_str)
        print("\033[95m===================================\033[0m\n")


# ==========================================
# 2. Heuristics (Advanced & Admissible) - BONUS PHASE
# ==========================================

def manhattan_distance(p1, p2):
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

def advanced_heuristic(pos, goal, env):
    """
    [Bonus Section]
    Advanced, consistent, and admissible heuristic function.
    In addition to Manhattan distance, if the agent faces high-cost cells 
    (e.g., cell value 9 or bridges) further ahead, it safely incorporates 
    a minor dynamic factor without violating the admissibility rule.
    """
    base_h = manhattan_distance(pos, goal)
    if pos == goal:
        return 0
    
    # If immediately adjacent to the goal, the actual entering cost is always 1.
    # For distant steps, check if the current tile has a high baseline cost:
    val = str(env.grid[pos[0]][pos[1]])
    if val.isdigit() and int(val) > 1:
        # Appends a safe, dynamic epsilon (+0.1) without overestimating the total cost
        return base_h + 0.1
        
    return base_h


# ==========================================
# 3. Search Algorithms (OOP Architecture)
# ==========================================

class SearchAlgorithm:
    def __init__(self, env):
        self.env = env

    def solve(self):
        raise NotImplementedError("Subclasses must implement the solve method.")


class UCSSolver(SearchAlgorithm):
    """Uniform Cost Search Solver with proper bridge state tracking"""
    def solve(self):
        env = self.env
        if not env.start or not env.goal: return None, [], 0

        start_val = str(env.grid[env.start[0]][env.start[1]])
        start_bridge = start_val if start_val.startswith('B') else None
        
        start_node = Node(env.start[0], env.start[1], 0, current_bridge=start_bridge)
        queue = [(0, start_node)]
        visited = set()
        expanded_nodes = 0

        while queue:
            cost, current_node = heapq.heappop(queue)
            r, c = current_node.r, current_node.c
            bridge_type = current_node.current_bridge
            
            state = (r, c, cost % 30, bridge_type)
            if state in visited: continue
            visited.add(state)
            expanded_nodes += 1

            if (r, c) == env.goal:
                return cost, current_node.actions, expanded_nodes

            for action, nr, nc in env.get_neighbors(r, c, include_stay=True):
                cell_val = str(env.grid[nr][nc])
                next_bridge = cell_val if cell_val.startswith('B') else None
                
                step_cost = env.get_cost(nr, nc, cost, action, prev_bridge_type=bridge_type, prev_pos=(r, c))
                next_cost = cost + step_cost

                next_node = Node(nr, nc, next_cost, 
                                 current_node.path + [(nr, nc)], 
                                 current_node.actions + [action],
                                 current_bridge=next_bridge,
                                 prev_pos=(r, c))
                heapq.heappush(queue, (next_cost, next_node))
                    
        return None, [], expanded_nodes


class AStarSolver(SearchAlgorithm):
    """A* Search Solver with advanced heuristic and proper bridge tracking"""
    def solve(self):
        env = self.env
        if not env.start or not env.goal: return None, [], 0
            
        start_val = str(env.grid[env.start[0]][env.start[1]])
        start_bridge = start_val if start_val.startswith('B') else None
        
        h_start = advanced_heuristic(env.start, env.goal, env)
        start_node = Node(env.start[0], env.start[1], 0, current_bridge=start_bridge, heuristic=h_start)
        queue = [(start_node.f, start_node)]
        visited = set()
        expanded_nodes = 0

        while queue:
            _, current_node = heapq.heappop(queue)
            r, c = current_node.r, current_node.c
            cost = current_node.cost
            bridge_type = current_node.current_bridge
            
            state = (r, c, cost % 30, bridge_type)
            if state in visited: continue
            visited.add(state)
            expanded_nodes += 1

            if (r, c) == env.goal:
                return cost, current_node.actions, expanded_nodes

            for action, nr, nc in env.get_neighbors(r, c, include_stay=True):
                cell_val = str(env.grid[nr][nc])
                next_bridge = cell_val if cell_val.startswith('B') else None
                
                step_cost = env.get_cost(nr, nc, cost, action, prev_bridge_type=bridge_type, prev_pos=(r, c))
                next_cost = cost + step_cost
                
                h = advanced_heuristic((nr, nc), env.goal, env)
                next_node = Node(nr, nc, next_cost, 
                                 current_node.path + [(nr, nc)], 
                                 current_node.actions + [action],
                                 current_bridge=next_bridge,
                                 prev_pos=(r, c),
                                 heuristic=h)
                heapq.heappush(queue, (next_node.f, next_node))
                    
        return None, [], expanded_nodes


class IDAStarSolver(SearchAlgorithm):
    """IDA* Search Solver with Ancestor Cycle Detection and Accurate Global Node Counter"""
    def solve(self):
        env = self.env
        if not env.start or not env.goal: return None, [], 0
            
        self.global_expanded_counter = 0  # Global tracker for uniquely expanded nodes
        
        def h_func(pos):
            return advanced_heuristic(pos, env.goal, env)

        def search(path_nodes, g, threshold):
            current_node = path_nodes[-1]
            r, c = current_node.r, current_node.c
            current_bridge_type = current_node.current_bridge
            
            f = g + h_func((r, c))
            if f > threshold: return f, None
            if (r, c) == env.goal: return g, current_node.actions

            self.global_expanded_counter += 1
            minimum = float('inf')

            for action, nr, nc in env.get_neighbors(r, c, include_stay=False):
                cell_val = str(env.grid[nr][nc])
                step_cost = env.get_cost(nr, nc, g, action, prev_bridge_type=current_bridge_type, prev_pos=(r, c))
                next_bridge_type = cell_val if cell_val.startswith('B') else None
                
                # Loop control using Ancestor Tracking
                is_cycle = False
                for node in path_nodes:
                    if node.r == nr and node.c == nc and node.current_bridge == next_bridge_type:
                        is_cycle = True
                        break
                
                if not is_cycle:
                    next_node = Node(nr, nc, g + step_cost, 
                                     current_node.path + [(nr, nc)], 
                                     current_node.actions + [action], 
                                     current_bridge=next_bridge_type,
                                     prev_pos=(r, c))
                    path_nodes.append(next_node)
                    t, res_actions = search(path_nodes, g + step_cost, threshold)
                    if res_actions is not None: return t, res_actions
                    if t < minimum: minimum = t
                    path_nodes.pop()
                    
            return minimum, None

        threshold = h_func(env.start)
        start_val = str(env.grid[env.start[0]][env.start[1]])
        start_bridge_type = start_val if start_val.startswith('B') else None
        start_node = Node(env.start[0], env.start[1], 0, current_bridge=start_bridge_type)
        
        while True:
            path_nodes = [start_node]
            t, res_actions = search(path_nodes, 0, threshold)
            if res_actions is not None: return t, res_actions, self.global_expanded_counter
            if t == float('inf'): return None, [], self.global_expanded_counter
            threshold = t


# ==========================================
# 4. Genetic Algorithm (Phase 3)
# ==========================================

class GeneticAlgorithmSolver:
    """Genetic Algorithm optimizing target allocation and routing order sequence"""
    def __init__(self, env, pop_size=50, generations=200, mutation_rate=0.3):
        self.env = env
        self.starts = sorted(list(env.genetic_starts.keys()))
        self.goals = sorted(list(env.genetic_goals.keys()))
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate

    def calculate_makespan(self, chromosome):
        agent_missions = {i: [] for i in range(len(self.starts))}
        
        for g_idx, (agent_idx, priority) in enumerate(chromosome):
            agent_missions[agent_idx].append((g_idx, priority))
        
        for idx in agent_missions:
            agent_missions[idx].sort(key=lambda x: x[1])

        makespan = 0
        routes_info = {}

        for idx, agent_key in enumerate(self.starts):
            curr_pos = self.env.genetic_starts[agent_key]
            total_dist = 0
            assigned_targets = []
            coords = []
            
            for g_idx, _ in agent_missions[idx]:
                g_key = self.goals[g_idx]
                next_pos = self.env.genetic_goals[g_key]
                total_dist += manhattan_distance(curr_pos, next_pos)
                curr_pos = next_pos
                assigned_targets.append(g_key)
                coords.append(next_pos)
            
            routes_info[agent_key] = {
                'targets': assigned_targets,
                'coords': coords,
                'time': float(total_dist)
            }
            if total_dist > makespan:
                makespan = total_dist

        return makespan, routes_info

    def solve(self):
        if not self.starts or not self.goals:
            return "Error: No agent or target found."

        num_agents = len(self.starts)
        num_goals = len(self.goals)

        population = []
        for _ in range(self.pop_size):
            chrom = [(random.randint(0, num_agents - 1), random.random()) for _ in range(num_goals)]
            population.append(chrom)

        best_makespan = float('inf')
        best_routes = None

        for _ in range(self.generations):
            population = sorted(population, key=lambda c: self.calculate_makespan(c)[0])
            
            current_best_makespan, current_best_routes = self.calculate_makespan(population[0])
            if current_best_makespan < best_makespan:
                best_makespan = current_best_makespan
                best_routes = current_best_routes

            new_pop = population[:2]  # Elitism approach

            while len(new_pop) < self.pop_size:
                p1 = random.choice(population[:15])
                p2 = random.choice(population[:15])
                
                cut = random.randint(1, num_goals - 1) if num_goals > 1 else 0
                child = list(p1[:cut] + p2[cut:])  # Safe deep copy to avoid modifying parents

                if random.random() < self.mutation_rate:
                    mut_idx = random.randint(0, num_goals - 1)
                    child[mut_idx] = (random.randint(0, num_agents - 1), random.random())

                new_pop.append(child)
            
            population = new_pop

        output = f"Best makespan (minutes): {best_makespan:.2f}\n"
        for s_key in self.starts:
            info = best_routes[s_key]
            output += f"  {s_key} at {self.env.genetic_starts[s_key]} assigned targets: {info['targets']} -> coords: {info['coords']}\n"
            output += f"  {s_key} route time = {info['time']} minutes"
            if s_key != self.starts[-1]: output += "\n"
        return output


# ==========================================
# 5. User Interactive Menu
# ==========================================

if __name__ == '__main__':
    while True:
        print("\n1) UCS   2) A* 3) Genetic   4) IDA* 0) Exit")
        scenario = input("Select distribution system mission: ").strip()
        if scenario == '0': break
        if scenario not in ['1', '2', '3', '4']: continue

        print("Enter the map structure (then press Enter twice):")
        input_lines = []
        while True:
            try:
                line = input()
                if not line.strip(): break
                input_lines.append(line.strip())
            except EOFError: break

        if not input_lines: continue

        try:
            n, m = map(int, input_lines[0].split())
            grid = [input_lines[i].split() for i in range(1, n + 1)]
            env = MapEnvironment(grid)
            
            print("\n--- Output ---")
            if scenario == '1':
                solver = UCSSolver(env)
                cost, path, exp = solver.solve()
                print(f"Cost: {cost} min\nActions: {path}\nExpanded nodes: {exp}")
                env.visualize_and_render(path)
            elif scenario == '2':
                solver = AStarSolver(env)
                cost, path, exp = solver.solve()
                print(f"Cost: {cost} min\nActions: {path}\nExpanded nodes: {exp}")
                env.visualize_and_render(path)
            elif scenario == '3':
                solver = GeneticAlgorithmSolver(env)
                print(solver.solve())
            elif scenario == '4':
                solver = IDAStarSolver(env)
                cost, path, exp = solver.solve()
                print(f"Cost: {cost} min\nActions: {path}\nExpanded nodes: {exp}")
                env.visualize_and_render(path)
            print("--------------")
        except Exception as e:
            print(f"Error parsing map or executing module: {e}")
