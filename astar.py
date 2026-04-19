import heapq
import math

def heuristic(a, b, mode="distance"):
    """Chebyshev heuristic — admissible for 8-directional movement."""
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    return max(dr, dc)   # same base regardless of mode (admissible lower-bound)


def astar(grid, start, goal, speed_map=None, mode="distance"):
    """
    Dual-mode A*.

    mode="distance"  → minimise total Euclidean path length (ignores speed_map)
    mode="time"      → minimise total travel time = edge_length / cell_speed

    Returns (path, total_cost) where cost is distance-metres or seconds.
    """
    rows, cols = grid.shape

    # Bounds / sanity checks
    if not (0 <= start[0] < rows and 0 <= start[1] < cols): return [], 0.0
    if not (0 <= goal[0]  < rows and 0 <= goal[1]  < cols): return [], 0.0
    if grid[goal[0],  goal[1]]  >= 1: return [], 0.0
    if grid[start[0], start[1]] >= 1: return [], 0.0
    if start == goal: return [start], 0.0

    open_set  = []
    heapq.heappush(open_set, (0.0, start))
    came_from = {}
    g_score   = {start: 0.0}

    SQRT2 = math.sqrt(2)

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            path = []
            node = current
            while node in came_from:
                path.append(node)
                node = came_from[node]
            path.append(start)
            path.reverse()
            return path, g_score[goal]

        cr, cc = current
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),
                       (-1,-1),(-1,1),(1,-1),(1,1)]:
            nr, nc = cr + dr, cc + dc
            neighbor = (nr, nc)
            if not (0 <= nr < rows and 0 <= nc < cols): continue
            if grid[nr, nc] >= 1: continue

            dist_cost = SQRT2 if (dr and dc) else 1.0

            if mode == "time" and speed_map is not None:
                # average speed across the two cells
                avg_speed = (speed_map[cr, cc] + speed_map[nr, nc]) / 2.0
                avg_speed = max(avg_speed, 0.05)   # prevent division by zero
                edge_cost = dist_cost / avg_speed
            else:
                edge_cost = dist_cost

            tentative_g = g_score[current] + edge_cost
            if tentative_g < g_score.get(neighbor, float('inf')):
                came_from[neighbor]  = current
                g_score[neighbor]    = tentative_g
                f = tentative_g + heuristic(neighbor, goal, mode)
                heapq.heappush(open_set, (f, neighbor))

    return [], 0.0


def path_length(path):
    """Total Euclidean length of a path in cells."""
    total = 0.0
    for i in range(1, len(path)):
        dr = path[i][0] - path[i-1][0]
        dc = path[i][1] - path[i-1][1]
        total += math.sqrt(dr*dr + dc*dc)
    return total


def path_time(path, speed_map):
    """Total travel time given a speed_map (cells/s at each cell)."""
    total = 0.0
    SQRT2 = math.sqrt(2)
    for i in range(1, len(path)):
        dr = path[i][0] - path[i-1][0]
        dc = path[i][1] - path[i-1][1]
        dist = SQRT2 if (dr and dc) else 1.0
        avg_speed = (speed_map[path[i-1][0], path[i-1][1]] +
                     speed_map[path[i][0],   path[i][1]]) / 2.0
        avg_speed = max(avg_speed, 0.05)
        total += dist / avg_speed
    return total
