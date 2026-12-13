"""MDP environment model for Smart Warehouse AI (TV2 - Day 1).

Implements state enumeration, terminal check, single-step movement/reward
simulation, and stochastic transition outcomes using only observation dicts.
"""

ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')
DELTAS = {
    'UP': (-1, 0),
    'RIGHT': (0, 1),
    'DOWN': (1, 0),
    'LEFT': (0, -1),
}
LEFT_OF = {
    'UP': 'LEFT',
    'RIGHT': 'UP',
    'DOWN': 'RIGHT',
    'LEFT': 'DOWN',
}
RIGHT_OF = {
    'UP': 'RIGHT',
    'RIGHT': 'DOWN',
    'DOWN': 'LEFT',
    'LEFT': 'UP',
}


def states(obs):
    """Return all reachable (row, col, carrying) states from obs['grid']."""
    grid = obs['grid']
    result = []
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch != '#':
                result.append((r, c, False))
                result.append((r, c, True))
    return result


def is_terminal(obs, state):
    """Return True if robot is carrying cargo and standing on the goal cell."""
    r, c, cargo = state
    goal = tuple(obs['goal'])
    return bool(cargo and (r, c) == goal)


def _manhattan(a, b):
    """Manhattan distance between two (row, col) coordinates."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _simulate_move(obs, state, direction):
    """Simulate a deterministic move in one direction and compute (next_state, reward)."""
    grid = obs['grid']
    height = len(grid)
    width = len(grid[0])
    pickup = tuple(obs['pickup'])
    goal = tuple(obs['goal'])
    rewards = obs['rewards']

    r, c, cargo = state
    dr, dc = DELTAS[direction]
    nr, nc = r + dr, c + dc

    hit_wall = not (0 <= nr < height and 0 <= nc < width) or grid[nr][nc] == '#'
    if hit_wall:
        nr, nc = r, c

    new_cargo = cargo or ((nr, nc) == pickup)
    next_state = (nr, nc, new_cargo)

    target_before = goal if cargo else pickup
    target_after = goal if new_cargo else pickup
    before_dist = _manhattan((r, c), target_before)
    after_dist = _manhattan((nr, nc), target_after)

    reward = rewards['step']
    if hit_wall:
        reward += rewards['collision']
    if not cargo and new_cargo:
        reward += rewards['pickup']
    if is_terminal(obs, next_state):
        reward += rewards['delivery']
    if new_cargo == cargo:
        reward += rewards['shaping_weight'] * (before_dist - after_dist)

    return next_state, reward


def transition_outcomes(obs, state, action):
    """Return merged list of (probability, next_state, reward, terminal) outcomes."""
    if action not in ACTIONS:
        raise ValueError(f'Unknown action: {action}')
    if is_terminal(obs, state):
        return [(1.0, state, 0.0, True)]

    p = obs['slip_probability']
    directions = (
        (action, 1.0 - p),
        (LEFT_OF[action], p / 2.0),
        (RIGHT_OF[action], p / 2.0),
    )

    merged = {}
    for direction, prob in directions:
        if prob == 0:
            continue
        next_state, reward = _simulate_move(obs, state, direction)
        terminal = is_terminal(obs, next_state)
        key = (next_state, reward, terminal)
        merged[key] = merged.get(key, 0.0) + prob

    return [
        (prob, next_state, reward, terminal)
        for (next_state, reward, terminal), prob in merged.items()
    ]
