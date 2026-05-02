import sys
from itertools import permutations

# ─── Cost Matrix (Worker x Machine) ─────────────────────────
# cost[i][j] = time/cost for worker i on machine j
cost_matrix = [
    [9,  2,  7,  8,  3,  6,  4,  5,  1,  10],  # Worker 0
    [6,  4,  3,  7,  8,  2,  9,  1,  5,  10],  # Worker 1
    [5,  8,  1,  9,  2,  7,  6,  3,  4,  10],  # Worker 2
    [7,  3,  9,  2,  1,  8,  5,  6,  10, 4 ],  # Worker 3
    [8,  6,  4,  1,  9,  3,  2,  10, 7,  5 ],  # Worker 4
    [3,  7,  2,  6,  4,  9,  1,  8,  10, 5 ],  # Worker 5
    [1,  9,  8,  3,  6,  5,  10, 2,  4,  7 ],  # Worker 6
    [4,  1,  6,  5,  10, 2,  3,  9,  8,  7 ],  # Worker 7
    [2,  5,  10, 4,  7,  1,  8,  6,  3,  9 ],  # Worker 8
    [10, 6,  5,  8,  3,  4,  7,  1,  9,  2 ],  # Worker 9
]

N = 10
INF = float('inf')

# ════════════════════════════════════════════════════════════
#  METHOD 1: HUNGARIAN ALGORITHM (Optimal O(n³))
# ════════════════════════════════════════════════════════════
def hungarian_algorithm(cost):
    n = len(cost)
    C = [row[:] for row in cost]

    # Step 1: Row reduction
    for i in range(n):
        min_val = min(C[i])
        C[i] = [x - min_val for x in C[i]]

    # Step 2: Column reduction
    for j in range(n):
        min_val = min(C[i][j] for i in range(n))
        for i in range(n):
            C[i][j] -= min_val

    assignment = [-1] * n
    assigned_cols = set()

    def find_assignment():
        for _ in range(n * n):
            assignment[:] = [-1] * n
            assigned_cols.clear()
            for i in range(n):
                for j in range(n):
                    if C[i][j] == 0 and j not in assigned_cols:
                        assignment[i] = j
                        assigned_cols.add(j)
                        break
            if all(a != -1 for a in assignment):
                return True

            covered_rows_set = set(i for i in range(n) if assignment[i] != -1)
            covered_cols_set = set(assignment[i] for i in range(n) if assignment[i] != -1)

            min_uncovered = INF
            for i in range(n):
                for j in range(n):
                    if i not in covered_rows_set and j not in covered_cols_set:
                        min_uncovered = min(min_uncovered, C[i][j])

            if min_uncovered == INF:
                break

            for i in range(n):
                for j in range(n):
                    if i not in covered_rows_set and j not in covered_cols_set:
                        C[i][j] -= min_uncovered
                    elif i in covered_rows_set and j in covered_cols_set:
                        C[i][j] += min_uncovered
        return all(a != -1 for a in assignment)

    find_assignment()

    if -1 in assignment:
        used = set(x for x in assignment if x != -1)
        available = [j for j in range(n) if j not in used]
        for i in range(n):
            if assignment[i] == -1:
                assignment[i] = available.pop(0)

    total = sum(cost[i][assignment[i]] for i in range(n))
    return assignment, total

# ════════════════════════════════════════════════════════════
#  METHOD 2: BRANCH AND BOUND
# ════════════════════════════════════════════════════════════
def branch_and_bound(cost):
    n = len(cost)
    best = [INF]
    best_assign = [[]]

    def solve(worker, assigned_machines, current_cost, current_assign):
        if current_cost >= best[0]:
            return
        if worker == n:
            if current_cost < best[0]:
                best[0] = current_cost
                best_assign[0] = current_assign[:]
            return
        for machine in range(n):
            if machine not in assigned_machines:
                assigned_machines.add(machine)
                current_assign.append(machine)
                solve(worker + 1, assigned_machines,
                      current_cost + cost[worker][machine],
                      current_assign)
                current_assign.pop()
                assigned_machines.remove(machine)

    solve(0, set(), 0, [])
    return best_assign[0], best[0]

# ════════════════════════════════════════════════════════════
#  METHOD 3: GREEDY ALGORITHM
# ════════════════════════════════════════════════════════════
def greedy_assignment(cost):
    n = len(cost)
    assigned_machines = set()
    assignment = []
    total = 0
    for i in range(n):
        best_machine = -1
        best_cost = INF
        for j in range(n):
            if j not in assigned_machines and cost[i][j] < best_cost:
                best_cost = cost[i][j]
                best_machine = j
        assignment.append(best_machine)
        assigned_machines.add(best_machine)
        total += best_cost
    return assignment, total

# ─── Display Results ─────────────────────────────────────────
print("=" * 65)
print("   FACTORY WORKER-MACHINE ASSIGNMENT OPTIMIZATION")
print("=" * 65)

print("\nCOST MATRIX (Worker x Machine):")
print(f"{'':>8}", end="")
for j in range(N):
    print(f"M{j:<4}", end="")
print()
print("-" * 58)
for i in range(N):
    print(f"Worker{i}: ", end="")
    for j in range(N):
        print(f"{cost_matrix[i][j]:<5}", end="")
    print()

g_assign, g_cost = greedy_assignment(cost_matrix)
h_assign, h_cost = hungarian_algorithm(cost_matrix)
sub = [row[:6] for row in cost_matrix[:6]]
bb_assign, bb_cost = branch_and_bound(sub)

print("\nGREEDY ALGORITHM (O(n²))")
print(f"{'Worker':<10} {'Machine':<12} {'Cost':<8}")
print("-" * 30)
for i in range(N):
    print(f"Worker {i:<4} Machine {g_assign[i]:<4} {cost_matrix[i][g_assign[i]]:<8}")
print(f"Total Cost: {g_cost}")

print("\nHUNGARIAN ALGORITHM (O(n³)) - OPTIMAL")
print(f"{'Worker':<10} {'Machine':<12} {'Cost':<8}")
print("-" * 30)
for i in range(N):
    print(f"Worker {i:<4} Machine {h_assign[i]:<4} {cost_matrix[i][h_assign[i]]:<8}")
print(f"Total Cost: {h_cost}")

print("\nBRANCH AND BOUND - 6x6 Subset Demo")
for i in range(6):
    print(f"Worker {i:<4} Machine {bb_assign[i]:<4} {sub[i][bb_assign[i]]:<8}")
print(f"Total Cost (6x6): {bb_cost}")

print("\nALGORITHM COMPARISON")
print(f"{'Algorithm':<25} {'Total Cost':<15} {'Complexity':<15} {'Optimal?'}")
print("-" * 65)
print(f"{'Greedy':<25} {g_cost:<15} {'O(n²)':<15} No")
print(f"{'Hungarian':<25} {h_cost:<15} {'O(n³)':<15} Yes")
print(f"{'Branch & Bound':<25} {'Exact':<15} {'O(n!)':<15} Yes")

print("\nCOMPLEXITY:")
print("  Greedy       -> O(n²) : Fast but NOT always optimal")
print("  Hungarian    -> O(n³) : Optimal, best for n=10")
print("  Branch&Bound -> O(n!) : Optimal but exponential")