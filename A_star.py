import matplotlib.pyplot as plt
import numpy as np
import heapq
import random

# Maze parameters
ROWS, COLS = 20, 20
WALL_PROB = 0.2
DIRECTIONS = [(-1,0), (1,0), (0,-1), (0,1)]

# Heuristic function
def heuristic(a, b): #calculating the Manhatten distance between a and b
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

# Maze generator
def generate_maze(rows, cols, wall_prob=0.3):
    maze = np.zeros((rows, cols), dtype=int)
    for i in range(rows):
        for j in range(cols):
            if random.random() < wall_prob:
                maze[i][j] = 1
    return maze

# A* algorithm
def a_star(maze, start, goal):
    rows, cols = maze.shape
    open_set = []
    heapq.heappush(open_set, (0, start)) # (f_score, position)

    came_from = {}
    g_score = {start: 0}

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path

        for dx, dy in DIRECTIONS:
            neighbor = (current[0]+dx, current[1]+dy)
            x, y = neighbor
            if 0 <= x < rows and 0 <= y < cols and maze[x, y] == 0:
                tentative_g = g_score[current] + 1
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score, neighbor))
                    came_from[neighbor] = current

    return None

# Maze display
def show_maze(maze, path=None, start=None, goal=None):
    fig, ax = plt.subplots()
    ax.imshow(maze, cmap='Greys')

    if path:
        y_coord = [p[1] for p in path]
        x_coord = [p[0] for p in path]
        ax.plot(y_coord, x_coord, color='pink', linewidth=3, label='Path')

    if start:
        ax.scatter(start[1], start[0], color='hotpink', s=100, label='Start')
    if goal:
        ax.scatter(goal[1], goal[0], color='red', s=100, label='Goal')

    ax.set_title('Maze with A*')
    ax.legend()
    plt.gca().invert_yaxis() #(0,0) at the top left corner
    plt.axis('off')
    plt.show()

# Main function
def main():
    max_attempts = 100
    attempt = 0
    path = None

    while attempt < max_attempts and path is None:
        maze = generate_maze(ROWS, COLS, WALL_PROB)
        start = (0, 0)
        goal = (ROWS-1, COLS-1)
        maze[start[0], start[1]] = 0
        maze[goal[0], goal[1]] = 0

        path = a_star(maze, start, goal)
        attempt += 1

    if path:
        print(f"Path found after {attempt} tries")
        show_maze(maze, path, start, goal)
    else:
        print(f"No path found after {max_attempts} tries")
        show_maze(maze, None, start, goal)

if __name__ == "__main__":
    main()
