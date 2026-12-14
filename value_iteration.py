"""Value Iteration solver for Smart Warehouse MDP (TV3 - Day 1).

Implements synchronous Bellman optimality updates and greedy policy extraction
using only the Python standard library and the team's agreed MDP interface:
    transitions[(state, action)] = [(probability, next_state, reward, terminal), ...]
"""

ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')


def expected_action_value(outcomes, values, gamma=0.99):
    """Compute Q(s, a) = sum_s' P(s'|s,a) * (R(s,a,s') + gamma * V(s')).

    Future discounted value is excluded whenever an outcome is terminal.
    """
    total = 0.0
    for prob, next_state, reward, terminal in outcomes:
        future_value = 0.0 if terminal else gamma * values.get(next_state, 0.0)
        total += prob * (reward + future_value)
    return total


def extract_policy(states, transitions, values, gamma=0.99):
    """Extract greedy deterministic policy pi(s) = argmax_a Q(s, a)."""
    policy = {}
    for state in states:
        best_action = None
        best_value = float('-inf')
        for action in ACTIONS:
            outcomes = transitions.get((state, action))
            if not outcomes:
                continue
            q_value = expected_action_value(outcomes, values, gamma=gamma)
            # Strict '>' keeps deterministic tie-breaking in ACTIONS order.
            if q_value > best_value:
                best_value = q_value
                best_action = action
        policy[state] = best_action if best_action is not None else ACTIONS[0]
    return policy


def value_iteration(states, transitions, gamma=0.99, epsilon=1e-6, max_iterations=1000):
    """Run synchronous Value Iteration and return (values, policy, iterations)."""
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f'gamma must be in [0, 1], got {gamma}')
    if epsilon < 0.0:
        raise ValueError(f'epsilon must be >= 0, got {epsilon}')
    if max_iterations < 0:
        raise ValueError(f'max_iterations must be >= 0, got {max_iterations}')

    state_list = list(states)
    if not state_list:
        return {}, {}, 0

    values = {state: 0.0 for state in state_list}
    iterations = 0

    for _ in range(max_iterations):
        new_values = {}
        delta = 0.0

        for state in state_list:
            q_values = [
                expected_action_value(transitions[(state, action)], values, gamma=gamma)
                for action in ACTIONS
                if transitions.get((state, action))
            ]
            best_q = max(q_values) if q_values else 0.0
            new_values[state] = best_q
            diff = abs(best_q - values[state])
            if diff > delta:
                delta = diff

        values = new_values
        iterations += 1
        if delta <= epsilon:
            break

    policy = extract_policy(state_list, transitions, values, gamma=gamma)
    return values, policy, iterations


def solve(states, transitions, gamma=0.99, epsilon=1e-6, max_iterations=1000):
    """Solve an MDP via Value Iteration and return policy dict {state: action}."""
    _values, policy, _iterations = value_iteration(
        states,
        transitions,
        gamma=gamma,
        epsilon=epsilon,
        max_iterations=max_iterations,
    )
    return policy
