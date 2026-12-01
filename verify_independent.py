#!/usr/bin/env python3
"""Independent exact verification, retained from the separate mathematical audit.

Run: python3 -u verify_independent.py > independent_checks.txt 2>&1
Dependencies: numpy, scipy. Exact arithmetic uses fractions.Fraction.
Finite computations are witnesses/checks; infinite proofs are in the companion proof.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations_with_replacement, product
from pathlib import Path
import hashlib
import json
import math
import platform
import random
import sys
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
COUNTS = Counter()


def require(kind, condition):
    if not condition:
        raise AssertionError(kind)
    COUNTS[kind] += 1




def size(i):
    return 1 << math.ceil(Q(i + 1, 2))


class Domain:
    """Finite restriction, keeping the original global destination enumeration."""
    def __init__(self, m):
        self.states = [('c', i, 0) for i in range(1, m + 1)]
        self.states += [('g', 0, 0), ('b', 0, 0)]
        for i in range(1, m + 1):
            self.states.extend((sgn, i, j) for sgn in ('g', 'b')
                               for j in range(size(i)))
        out = [s for s in self.states if s[0] != 'c']
        self.power = {s: j for j, s in enumerate(out, 1)}
        self.power.update({('c', i, 0): i for i in range(1, m + 1)})
        self.points = [(s, a) for s in self.states for a in (0, 1)]
        self.ix = {s: j for j, s in enumerate(self.states)}

    def kernel(self, z, zz):
        s, _ = z
        t, _ = zz
        return Q(s[0] == t[0], 2) + (Q(1, 2 ** (self.power[s] + 1)) if z == zz else Q(0))

    def row(self, h, z, theta):
        s, a = z
        kind, i, _ = s
        if h == 1 and kind == 'c':
            sign = 'g' if a == theta[i - 1] else 'b'
            return {(sign, i, j): Q(1, size(i)) for j in range(size(i))}
        dest = ('g' if kind == 'g' else 'b', 0, 0)
        return {dest: Q(1)}


def ldl(matrix):
    """Generic rational LDL^T elimination; no rank-one inverse formula."""
    n = len(matrix)
    lower = [[Q(i == j) for j in range(n)] for i in range(n)]
    diag = []
    for j in range(n):
        pivot = matrix[j][j] - sum((lower[j][k] ** 2 * diag[k] for k in range(j)), Q(0))
        require('exact positive LDL pivots', pivot > 0)
        diag.append(pivot)
        for i in range(j + 1, n):
            lower[i][j] = (matrix[i][j] - sum(
                (lower[i][k] * lower[j][k] * diag[k] for k in range(j)), Q(0))) / pivot
    return lower, diag


def energy(factor, vec):
    lower, diag = factor
    y = []
    for i, value in enumerate(vec):
        y.append(value - sum((lower[i][j] * y[j] for j in range(i)), Q(0)))
    return sum((a * a / b for a, b in zip(y, diag)), Q(0))


def finite_mdp_audit():
    print('\nEXACT FINITE MDP / GENERIC LDL RKHS NORMS / DYNAMIC PROGRAMMING')
    for m in range(1, 5):
        d = Domain(m)
        groups = [[j for j, z in enumerate(d.points) if z[0][0] == c] for c in ('c', 'g', 'b')]
        factors = [ldl([[d.kernel(d.points[i], d.points[j]) for j in g] for i in g]) for g in groups]

        def norm2(v):
            return sum((energy(fac, [v[j] for j in g]) for fac, g in zip(factors, groups)), Q(0))

        for z in d.points:
            require('diagonal bound', 0 < d.kernel(z, z) <= Q(3, 4))
        reward = [Q(z[0][0] == 'g') for z in d.points]
        require('finite reward norm', norm2(reward) <= 2)
        maxnorm = Q(0)
        minbackup = None
        for theta in product((0, 1), repeat=m):
            transitions = {}
            for h in (1, 2):
                rows = [d.row(h, z, theta) for z in d.points]
                transitions[h] = rows
                for row in rows:
                    require('exact row normalization', sum(row.values(), Q(0)) == 1)
                    require('nonnegative in-domain probabilities', all(v >= 0 and s in d.ix for s, v in row.items()))
                for dest in d.states:
                    val = norm2([row.get(dest, Q(0)) for row in rows])
                    require('every finite transition column norm', 0 <= val <= 4)
                    maxnorm = max(maxnorm, val)
            backup = [sum((p * Q(s[0] == 'g') for s, p in row.items()), Q(0)) for row in transitions[1]]
            bn = norm2(backup)
            require('finite backup orthogonal lower bound', bn >= 2 ** (m + 1) - 2)
            minbackup = bn if minbackup is None else min(minbackup, bn)
            for horizon in (1, 2, 4, 9):
                values = {s: Q(0) for s in d.states}
                for h in range(horizon, 0, -1):
                    qvals = {}
                    for j, z in enumerate(d.points):
                        row = transitions[1 if h == 1 else 2][j]
                        reward_h = Q(h >= 2 and z[0][0] == 'g')
                        qvals[z] = reward_h + sum((p * values[s] for s, p in row.items()), Q(0))
                    values = {s: max(qvals[(s, 0)], qvals[(s, 1)]) for s in d.states}
                for i, correct in enumerate(theta, 1):
                    s = ('c', i, 0)
                    require('DP optimal start value', values[s] == horizon - 1)
                    require('DP correct/wrong action gap', qvals[(s, correct)] == horizon - 1 and qvals[(s, 1-correct)] == 0)
        print(f'  m={m}, states={len(d.states)}, models={2**m}, max column norm^2={maxnorm}, min backup norm^2={minbackup}')
    for i in range(1, 2049):
        require('infinite private column exact coefficient', Q(2 ** (i + 1), size(i) ** 2) == (Q(1) if i % 2 else Q(1, 2)))
        require('exact context contrast distance', Q(1, 2**i) == 2 * Q(1, 2**(i+1)))
        require('diverging backup prefix bound', sum(1 << j for j in range(1, i + 1)) == (1 << (i + 1)) - 2)
    print('  Infinite-family column constants checked exactly through i=2048; analytical exhaustiveness in referee report.')


def determinant(matrix):
    a = [list(row) for row in matrix]
    result = Q(1)
    for j in range(len(a)):
        if a[j][j] == 0:
            pivot = next((i for i in range(j + 1, len(a)) if a[i][j]), None)
            if pivot is None:
                return Q(0)
            a[j], a[pivot] = a[pivot], a[j]
            result = -result
        p = a[j][j]
        result *= p
        for i in range(j + 1, len(a)):
            ratio = a[i][j] / p
            for k in range(j + 1, len(a)):
                a[i][k] -= ratio * a[j][k]
    return result


def count_determinant(d, design, rho=Q(1)):
    """Separate determinant-lemma reduction to distinct inputs and class sums."""
    count = Counter(design)
    det = Q(1)
    sums = defaultdict(Q)
    for z, number in count.items():
        pivot = 1 + Q(number, 2 ** (d.power[z[0]] + 1)) / rho
        det *= pivot
        sums[z[0][0]] += Q(number, 2) / (rho * pivot)
    for value in sums.values():
        det *= 1 + value
    return det


def information_audit():
    print('\nINFORMATION GAIN: EXACT DETERMINANTS, REPEATS, EIGENVALUES, REGULARIZATION')
    d = Domain(5)
    pool = [d.points[j] for j in (0, 1, 2, 3, 10, 12)]
    for n in range(1, 7):
        maximum = 0.0
        for ids in combinations_with_replacement(range(len(pool)), n):
            design = [pool[i] for i in ids]
            for rho in (Q(1), Q(1, 4), Q(2)):
                mat = [[Q(i == j) + d.kernel(z, zz) / rho for j, zz in enumerate(design)] for i, z in enumerate(design)]
                direct = determinant(mat)
                require('exact repeated-input determinant lemma', direct == count_determinant(d, design, rho))
                require('positive regularized determinant', direct > 0)
                if rho == 1:
                    maximum = max(maximum, math.log(direct) / 2)
        N = (n-1).bit_length()
        bound = (4*N+3) * math.log1p(n) / 2 + Q(1, 8)
        require('exhaustive finite design maximum', maximum <= bound)
        print(f'  exhaustive n={n}: max gamma on six-point pool={maximum:.12f}, claimed bound={bound:.12f}')
    rng = random.Random(182763)
    pool = d.points + [(('c', 1000, 0), a) for a in (0, 1)]
    d.power[('c', 1000, 0)] = 1000
    worst = 0.0
    for n in (1, 2, 3, 8, 17, 32, 65, 128):
        for trial in range(5):
            design = ([pool[trial]] * n if trial == 0 else [rng.choice(pool) for _ in range(n)])
            gram = np.array([[float(d.kernel(z, zz)) for zz in design] for z in design])
            chol = np.linalg.cholesky(np.eye(n) + gram)
            logdet = 2 * sum(math.log(x) for x in chol.diagonal())
            reconstructed = np.einsum('ik,jk->ij', chol, chol, optimize=False)
            require('regularized Cholesky reconstruction', np.max(np.abs(reconstructed - np.eye(n) - gram)) < 1e-10)
            require('numeric vs exact-count log determinant', abs(logdet - math.log(count_determinant(d, design))) < 1e-10)
            for N in (0, 1, 2, 5, (n-1).bit_length()):
                head = np.array([[0.5*(z[0][0] == zz[0][0]) +
                                  (2.0**(-d.power[z[0]]-1) if z == zz and d.power[z[0]] <= N else 0)
                                  for zz in design] for z in design])
                tail = gram - head
                require('head PSD', np.linalg.eigvalsh(head).min() >= -1e-10)
                require('tail PSD including repeated inputs', np.linalg.eigvalsh(tail).min() >= -1e-10)
                eig = np.linalg.eigvalsh(head)
                require('head rank at most 4N+3', int((eig > 1e-9).sum()) <= 4*N+3)
                require('each head eigenvalue at most n', eig.max() <= n + 1e-10)
                require('head trace at most n', np.trace(head) <= n + 1e-10)
                require('tail trace factor', np.trace(tail) <= n * 2.0**(-N-2) + 1e-10)
                head_chol = np.linalg.cholesky(np.eye(n) + head)
                inc = logdet - 2 * sum(math.log(x) for x in head_chol.diagonal())
                trace_product = np.trace(np.linalg.solve(np.eye(n) + head, tail))
                require('logdet perturbation first step', inc <= trace_product + 1e-10)
                require('logdet perturbation second step', trace_product <= np.trace(tail) + 1e-10)
                require('all-N information bound', logdet/2 <= (4*N+3)*math.log1p(n)/2 + n*2.0**(-N-3) + 1e-10)
            N = (n-1).bit_length()
            require('ceil log2 exact and tail 1/8', 2**N >= n and Q(n, 2**(N+3)) <= Q(1, 8))
            final = (4*N+3)*math.log1p(n)/2 + 0.125
            worst = max(worst, (logdet/2)/final)
    print(f'  40 large/repeated designs: all head/tail and eigenvalue steps passed; max gamma/bound={worst:.8f}')
    print('  Natural logs used throughout; only N=ceil(log2 n) uses base two. Displayed bound has rho=1.')


def strategy_game(schedule):
    contexts = sorted(set(schedule))
    models = list(product((0, 1), repeat=len(contexts)))
    seen = []
    slots = []
    for t, ctx in enumerate(schedule):
        for prefix in product((0, 1), repeat=len(seen)):
            slots.append((t, tuple(zip(seen, prefix))))
        if ctx not in seen:
            seen.append(ctx)
    slot_index = {key: i for i, key in enumerate(slots)}
    strategies = list(product((0, 1), repeat=len(slots)))
    losses = []
    for actions in strategies:
        row = []
        for model in models:
            bits = dict(zip(contexts, model))
            known = {}
            loss = 0
            for t, ctx in enumerate(schedule):
                action = actions[slot_index[(t, tuple(known.items()))]]
                loss += action != bits[ctx]
                known[ctx] = bits[ctx]
            row.append(loss)
        losses.append(row)
    matrix = np.array(losses, dtype=float)
    nstrat = len(strategies)
    sol = linprog(np.r_[np.zeros(nstrat), 1.0], A_ub=np.c_[matrix.T, -np.ones(len(models))],
                  b_ub=np.zeros(len(models)), A_eq=[np.r_[np.ones(nstrat), 0.0]], b_eq=[1.0],
                  bounds=[(0, None)]*nstrat+[(None, None)], method='highs')
    require('minimax LP solver success', sol.success)
    value = Q(len(contexts), 2)
    require('minimax LP numerical optimum', abs(sol.fun-float(value)) < 1e-9)
    # EXACT dual certificate: fair fixed-model prior lower-bounds every pure strategy.
    for row in losses:
        require('exact LP dual certificate', Q(sum(row), len(models)) >= value)
    # EXACT primal certificate: independent fair action for every first context,
    # then its observed correct bit. Locate these as deterministic strategies.
    selected = []
    for coins in models:
        coins = dict(zip(contexts, coins))
        actions = tuple(dict(known).get(schedule[t], coins[schedule[t]]) for t, known in slots)
        selected.append(strategies.index(actions))
    for j in range(len(models)):
        require('exact LP primal certificate', Q(sum(losses[i][j] for i in selected), len(selected)) == value)
    print(f'  schedule={schedule}, pure strategies={nstrat}, fixed models={len(models)}, exact primal=dual={value}')


def belief_value(schedule):
    m = max(schedule, default=-1) + 1
    models = tuple(product((0, 1), repeat=m))
    @lru_cache(None)
    def evaluate(t, possible):
        if t == len(schedule):
            return Q(0)
        costs = []
        for a in (0, 1):
            branches = defaultdict(list)
            immediate = Q(0)
            for bits in possible:
                good = a == bits[schedule[t]]
                immediate += Q(not good, len(possible))
                branches[good].append(bits)
            costs.append(immediate + sum((Q(len(branch), len(possible))*evaluate(t+1, tuple(branch))
                                          for branch in branches.values()), Q(0)))
        return min(costs)
    return evaluate(0, models)


def regret_audit():
    print('\nEXACT FINITE-RESTRICTION MINIMAX GAMES (units of H-1)')
    for schedule in ((), (0,), (0, 1), (0, 1, 2), (0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)):
        strategy_game(schedule)
    for n in range(7):
        for schedule in product(range(3), repeat=n):
            require('exact posterior-tree Bayes value', belief_value(schedule) == Q(len(set(schedule)), 2))
    print('  All 1093 schedules through length six over three contexts: exact posterior-tree lower bound passed.')
    print('\nSINGLE FIXED ADVERSE MODEL: EXACT RANDOMIZED MEMORY/FEEDBACK TRANSDUCER')
    law = {j: Q(1, 3) for j in range(3)}
    total = Q(0)
    bits = []
    # This learner uses random private memory, its previous actions, and uniformly
    # sampled nuisance block labels. Integrate all of them, rather than plug in
    # an arbitrary unconditional action probability unrelated to a learner.
    for i in range(1, 17):
        probs = {s: Q((7*s + 3*i + 2) % 13, 12) for s in law}
        p = sum((mass*probs[s] for s, mass in law.items()), Q(0))
        bit = 0 if p >= Q(1, 2) else 1
        bits.append(bit)
        error = p if bit == 0 else 1-p
        total += error
        require('fixed theta each error at least half', error >= Q(1, 2))
        require('fixed theta every prefix', total >= Q(i, 2))
        new = defaultdict(Q)
        for memory, mass in law.items():
            for action in (0, 1):
                actionprob = probs[memory] if action else 1-probs[memory]
                good = action == bit
                for label in range(size(i)):
                    dest = (memory + action + 2*good + label) % 3
                    new[dest] += mass*actionprob/size(i)
        law = dict(new)
        require('randomized-history law normalized', sum(law.values(), Q(0)) == 1)
    print(f'  Recursively fixed theta prefix={bits}; all 16 exact prefix bounds passed.')
    print('  Quantifier checked analytically: for EACH fixed nonanticipating learner EXISTS theta FOR ALL budgets.')


def main():
    print('Independent construction audit')
    print('Python:', platform.python_version(), 'numpy:', np.__version__)
    print('Audit script SHA256:', hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    finite_mdp_audit()
    information_audit()
    regret_audit()
    print('\nASSERTION COUNTS')
    for name, count in sorted(COUNTS.items()):
        print(f'  {name}: {count}')
    print('TOTAL ASSERTIONS:', sum(COUNTS.values()))
    print('RESULT: PASS. Finite exact certificates and numerical checks; see referee for infinite proofs and source scope.')


if __name__ == '__main__':
    main()
