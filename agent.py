"""SMART WAREHOUSE AI CHALLENGE — STUDENT SUBMISSION

Self-contained Value Iteration agent integrating the team's MDP environment
model and Bellman optimality solver using only the Python standard library.

Interface:
    agent = Agent()
    agent.reset(obs)          # called at the beginning of EVERY evaluation episode
    action = agent.act(obs)   # called each turn; must return one of ACTIONS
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


def _manhattan(a, b):
    """Return Manhattan distance between two (row, col) positions."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _states(obs):
    """Enumerate all reachable (row, col, carrying) states from obs['grid']."""
    grid = obs['grid']
    result = []
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch != '#':
                result.append((r, c, False))
                result.append((r, c, True))
    return result


def _is_terminal(obs, state):
    """Return True if the robot is carrying cargo at the goal cell."""
    r, c, cargo = state
    goal = tuple(obs['goal'])
    return bool(cargo and (r, c) == goal)


def _simulate_move(obs, state, direction):
    """Simulate a single deterministic move and return (next_state, reward)."""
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
    if _is_terminal(obs, next_state):
        reward += rewards['delivery']
    if new_cargo == cargo:
        reward += rewards['shaping_weight'] * (before_dist - after_dist)

    return next_state, reward


def _transition_outcomes(obs, state, action):
    """Return merged (probability, next_state, reward, terminal) outcomes."""
    if _is_terminal(obs, state):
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
        terminal = _is_terminal(obs, next_state)
        key = (next_state, reward, terminal)
        merged[key] = merged.get(key, 0.0) + prob

    return [
        (prob, next_state, reward, terminal)
        for (next_state, reward, terminal), prob in merged.items()
    ]


def _expected_action_value(outcomes, values, gamma=0.99):
    """Compute Q(s, a) without adding future value on terminal transitions."""
    total = 0.0
    for prob, next_state, reward, terminal in outcomes:
        future_value = 0.0 if terminal else gamma * values.get(next_state, 0.0)
        total += prob * (reward + future_value)
    return total


def _extract_policy(states, transitions, values, gamma=0.99):
    """Extract greedy deterministic policy pi(s) = argmax_a Q(s, a)."""
    policy = {}
    for state in states:
        best_action = None
        best_value = float('-inf')
        for action in ACTIONS:
            outcomes = transitions.get((state, action))
            if not outcomes:
                continue
            q_value = _expected_action_value(outcomes, values, gamma=gamma)
            if q_value > best_value:
                best_value = q_value
                best_action = action
        policy[state] = best_action if best_action is not None else ACTIONS[0]
    return policy


def _solve_value_iteration(states, transitions, gamma=0.99, epsilon=1e-6, max_iterations=1000):
    """Run synchronous Value Iteration and return greedy policy dict."""
    if not states:
        return {}

    values = {state: 0.0 for state in states}
    for _ in range(max_iterations):
        new_values = {}
        delta = 0.0
        for state in states:
            q_values = [
                _expected_action_value(transitions[(state, action)], values, gamma=gamma)
                for action in ACTIONS
                if transitions.get((state, action))
            ]
            best_q = max(q_values) if q_values else 0.0
            new_values[state] = best_q
            diff = abs(best_q - values[state])
            if diff > delta:
                delta = diff
        values = new_values
        if delta <= epsilon:
            break

    return _extract_policy(states, transitions, values, gamma=gamma)


class Agent:
    """Self-contained MDP + Value Iteration planning agent."""

    def __init__(self, gamma=0.99, epsilon=1e-6, max_iterations=1000):
        self.gamma = gamma
        self.epsilon = epsilon
        self.max_iterations = max_iterations
        self.policy = {}
        self._plan_key = None
        self.last_observation = None

    @staticmethod
    def _make_plan_key(obs):
        """Return a hashable key identifying the MDP layout and parameters."""
        return (
            tuple(obs['grid']),
            tuple(obs['pickup']),
            tuple(obs['goal']),
            obs['slip_probability'],
            tuple(sorted(obs['rewards'].items())),
        )

    def _plan(self, obs):
        """Build the MDP transition table from obs and solve for the optimal policy."""
        states = _states(obs)
        transitions = {
            (state, action): _transition_outcomes(obs, state, action)
            for state in states
            for action in ACTIONS
        }
        self.policy = _solve_value_iteration(
            states,
            transitions,
            gamma=self.gamma,
            epsilon=self.epsilon,
            max_iterations=self.max_iterations,
        )
        self._plan_key = self._make_plan_key(obs)

    def reset(self, obs):
        """Initialize the agent for a new episode and compute the MDP policy."""
        self.last_observation = obs
        self._plan(obs)

    def act(self, obs):
        """Return the optimal action for the current observed state."""
        self.last_observation = obs
        plan_key = self._make_plan_key(obs)
        if not self.policy or self._plan_key != plan_key:
            self._plan(obs)

        pos = obs['position']
        state = (int(pos[0]), int(pos[1]), bool(obs['carrying']))
        return self.policy.get(state, ACTIONS[0])
