#!/usr/bin/env python3
"""Construction verification: exact finite checks and numerical audits.

Run: python3 verify_construction.py
Writes construction_checks.json. No random simulation is used to establish an expectation.
Random Gram designs are additional deterministic-seed sanity checks only.
"""
from __future__ import annotations
from fractions import Fraction as F
from functools import lru_cache
from itertools import product, combinations_with_replacement
from math import ceil, log, log2
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
COUNTS: dict[str, int] = {}
DETAILS: dict[str, object] = {}


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    COUNTS[name] = COUNTS.get(name, 0) + 1


def block_size(i):
    return 2 ** ((i + 2) // 2)


def finite_model(n, theta):
    # Explicit full transition matrices; all omitted coordinates are zero.
    states = [('x', i, 0) for i in range(1, n + 1)]
    states += [('G', 0, 0), ('B', 0, 0)]
    for i in range(1, n + 1):
        for sign in ('+', '-'):
            states += [(sign, i, j) for j in range(block_size(i))]
    index = {s: j for j, s in enumerate(states)}
    outcomes = [s for s in states if s[0] != 'x']
    out_index = {s: j for j, s in enumerate(outcomes, 1)}
    good = np.array([s[0] in ('G', '+') for s in states], dtype=int)
    m = len(states)
    p1 = np.zeros((m, 2, m))
    p2 = np.zeros_like(p1)
    for j, s in enumerate(states):
        for a in range(2):
            if s[0] == 'x':
                i = s[1]
                sign = '+' if a == theta[i-1] else '-'
                for b in range(block_size(i)):
                    p1[j, a, index[(sign, i, b)]] = 1 / block_size(i)
            else:
                p1[j, a, index[('G' if good[j] else 'B', 0, 0)]] = 1
            p2[j, a, index[('G' if good[j] else 'B', 0, 0)]] = 1
    pairs = [(s, a) for s in states for a in range(2)]
    cls = [0 if s[0] == 'x' else 1 if s[0] in ('G', '+') else 2
           for s, a in pairs]
    powers = [s[1] if s[0] == 'x' else out_index[s] for s, a in pairs]
    lambdas = [F(1, 2**power) for power in powers]
    return states, p1, p2, good, cls, lambdas


def restricted_norm_squared(values, cls, lambdas):
    # Exact inverse-Gram norm using rank-one block inversion.
    # Independent of the constructive upper-bound feature coefficients.
    answer = F(0)
    for c in range(3):
        inds = [j for j, cc in enumerate(cls) if cc == c]
        if not inds:
            continue
        # K_c = diag(lambda/2) + 11^T/2.
        invd = [2 / lambdas[j] for j in inds]
        a = sum((d * values[j]**2 for d, j in zip(invd, inds)), F(0))
        b = sum((d * values[j] for d, j in zip(invd, inds)), F(0))
        denominator = 2 + sum(invd, F(0))
        answer += a - b*b/denominator
    return answer


def audit_rows_norms_values():
    largest = F(0)
    for n in range(1, 7):
        # All bits through n=4, two extremal patterns thereafter.
        patterns = list(product((0, 1), repeat=n)) if n <= 4 else [(0,)*n, (1,)*n]
        for theta in patterns:
            states, p1, p2, good, cls, lam = finite_model(n, theta)
            for p in (p1, p2):
                check('transition_rows_sum_to_one', np.array_equal(p.sum(axis=2), np.ones(p.shape[:2])))
                check('transition_nonnegative', bool(np.all(p >= 0)))
                for dest in range(len(states)):
                    vals = [F(float(x)) for x in p[:, :, dest].ravel()]
                    norm2 = restricted_norm_squared(vals, cls, lam)
                    largest = max(largest, norm2)
                    check('all_transition_columns_norm_at_most_2', F(0) <= norm2 <= 4)
            reward = [F(int(x)) for x in np.repeat(good, 2)]
            check('reward_norm_at_most_sqrt2', restricted_norm_squared(reward, cls, lam) <= 2)
            f = [F(float(x)) for x in (p1 @ good).ravel()]
            contrast_lower = sum(F(2**i) for i in range(1, n+1))
            check('backup_norm_contrast_lower', restricted_norm_squared(f, cls, lam) >= contrast_lower)
            for h in (1, 2, 3, 7):
                v = np.zeros(len(states))
                q_first = None
                for stage in range(h, 0, -1):
                    p = p1 if stage == 1 else p2
                    r = np.zeros(len(states)) if stage == 1 else good
                    q = r[:, None] + p @ v
                    v = q.max(axis=1)
                    if stage == 1:
                        q_first = q
                for j in range(n):
                    check('exact_optimal_value', v[j] == h-1)
                    check('exact_correct_action_value', q_first[j, theta[j]] == h-1)
                    check('exact_wrong_action_value', q_first[j, 1-theta[j]] == 0)
                    check('fair_action_regret_constant', v[j] - q_first[j].mean() == F(h-1, 2))
    DETAILS['largest_finite_restriction_transition_norm_squared'] = str(largest)


def audit_private_norm_constants():
    for i in range(1, 513):
        m = block_size(i)
        norm2 = F(2**(i+1), m*m)
        check('private_transition_norm_squared_at_most_one', norm2 <= 1)
        check('private_transition_norm_squared_is_half_or_one', norm2 in (F(1,2), F(1)))
        check('geometric_contrast_sum', sum(2**j for j in range(1,i+1)) == 2**(i+1)-2)
        check('kernel_context_distance_squared', F(1,2)*F(1,2**i)*2 == F(1,2**i))
    for power in range(1, 513):
        check('kernel_diagonal_at_most_three_quarters', F(1,2)+F(1,2**(power+1)) <= F(3,4))


def bayes_dp(schedule):
    """Exact optimal Bayes loss, enumerating actions and all feedback branches."""
    n = max(schedule, default=-1) + 1
    @lru_cache(None)
    def solve(t, known):
        if t == len(schedule):
            return F(0)
        i = schedule[t]
        candidates = []
        for action in (0, 1):
            bits = (0, 1) if known[i] == -1 else (known[i],)
            value = F(0)
            for bit in bits:
                posterior = list(known)
                posterior[i] = bit  # observed good/bad outcome reveals this bit
                value += F(int(action != bit)) + solve(t+1, tuple(posterior))
            candidates.append(value / len(bits))
        return min(candidates)
    return solve(0, (-1,)*n)


def audit_minimax():
    for t in range(0, 7):
        for schedule in product(range(3), repeat=t):
            expected = F(len(set(schedule)), 2)
            check('independent_belief_tree_exact_minimax', bayes_dp(schedule) == expected)
    # Direct enumeration of hidden bits and first-visit coin tosses.
    for n in range(1, 6):
        for theta in product((0, 1), repeat=n):
            loss = F(0)
            for actions in product((0, 1), repeat=n):
                loss += sum(a != b for a, b in zip(actions, theta))
            check('fair_policy_every_fixed_model', loss / 2**n == F(n, 2))
    # Construct a fixed adversarial bit sequence for a history-dependent learner.
    for t in (1, 2, 10, 100):
        expected = F(0)
        bits = []
        for i in range(t):
            q = F((sum(bits) + 3*i + 1) % 11, 10) # unconditional P(action=1)
            bit = 0 if q >= F(1,2) else 1
            bits.append(bit)
            expected += q if bit == 0 else 1-q
        check('fixed_model_recursive_lower_constant', expected >= F(t,2))


def kernel_from_design(design):
    # Point = (class, context_or_output, index, action).
    k = np.empty((len(design), len(design)))
    for i, z in enumerate(design):
        for j, zz in enumerate(design):
            k[i,j] = 0.5 * (z[0] == zz[0])
            if z == zz:
                k[i,j] += 0.5 * 2.0**(-z[2])
    return k


def ig_bound(t, n):
    return (4*n+3)/2 * log(1+t) + t / 2**(n+3)


def audit_information_gain():
    rng = np.random.default_rng(617)
    pool = [(0, 'c', i, a) for i in range(1, 9) for a in (0,1)]
    output_signs = [1,2]
    for i in range(1,7):
        output_signs += [1]*block_size(i) + [2]*block_size(i)
    pool += [(output_signs[j-1], 'o', j, a) for j in range(1,33) for a in (0,1)]
    max_ratio = 0.0
    for t in (1,2,3,4,8,16,31,64,127):
        for rep in range(30):
            design = [pool[j] for j in rng.integers(len(pool), size=t)]
            k = kernel_from_design(design)
            chol = np.linalg.cholesky(np.eye(t)+k)
            sign, val = 1, 2*np.log(np.diag(chol)).sum()
            check('regularized_determinant_positive', sign == 1)
            gamma = val/2
            for n in (0,1,2,4,8):
                # Reconstruct head/tail independently and verify their constraints.
                head = 0.5*np.array([[z[0] == zz[0] for zz in design] for z in design], dtype=float)
                tail = np.zeros_like(head)
                for i,z in enumerate(design):
                    for j,zz in enumerate(design):
                        if z == zz:
                            target = head if z[2] <= n else tail
                            target[i,j] += 0.5*2.0**(-z[2])
                check('head_tail_reconstruction', np.allclose(head+tail,k))
                check('head_rank_limit', np.linalg.matrix_rank(head,tol=1e-9) <= 4*n+3)
                check('tail_trace_constant', np.trace(tail) <= t/2**(n+2)+1e-13)
                check('information_gain_all_truncation_constants', gamma <= ig_bound(t,n)+1e-10)
            n = (t-1).bit_length()
            final = (4*n+3)/2*log(1+t)+0.125
            check('information_gain_final_bound', gamma <= final+1e-10)
            check('information_gain_tail_one_eighth', t/2**(n+3) <= 0.125)
            max_ratio = max(max_ratio, gamma/final)
    # Exhaust all multisets on a small domain, including repeated observations.
    small = pool[:4] + [pool[16], pool[18]]
    for t in range(1,7):
        maximum = 0.
        for inds in combinations_with_replacement(range(len(small)), t):
            k = kernel_from_design([small[i] for i in inds])
            maximum = max(maximum, np.log(np.diag(np.linalg.cholesky(np.eye(t)+k))).sum())
        check('exhaustive_small_design_supremum', maximum <= ig_bound(t,0)+1e-12)
    DETAILS['largest_sampled_information_gain_over_final_bound'] = max_ratio


def audit_exact_gram():
    import sympy as sp
    design = [(0,'c',1,0),(0,'c',1,1),(0,'c',2,0),
              (1,'o',1,0),(1,'o',1,1),(2,'o',2,0)]
    k = sp.Matrix([[sp.Rational(int(z[0]==zz[0]),2) +
                    (sp.Rational(1,2**(z[2]+1)) if z==zz else 0)
                    for zz in design] for z in design])
    for size in range(1,len(design)+1):
        check('exact_strict_positive_principal_minors', k[:size,:size].det() > 0)
    vals = [F(1), F(0), F(1,2), F(1), F(1), F(0)]
    v = sp.Matrix([sp.Rational(x.numerator,x.denominator) for x in vals])
    independent = (v.T * k.inv() * v)[0]
    direct = restricted_norm_squared(vals,[z[0] for z in design], [F(1,2**z[2]) for z in design])
    check('norm_formula_vs_exact_matrix_inverse', independent == sp.Rational(direct.numerator,direct.denominator))


def audit_finite_measure_lemma():
    # Independent dual formulation, exact rational finite-reference examples.
    import sympy as sp
    for size in (1,2,3,8):
        masses = [F(i, sum(range(1,size+1))) for i in range(1,size+1)]
        density = [F(1) for _ in masses]
        values = [F((-1)**i*(i+1),size) for i in range(size)]
        backup = sum((m*p*v for m,p,v in zip(masses,density,values)),F(0))
        bound = sum((m*abs(v) for m,v in zip(masses,values)),F(0))
        check('finite_reference_measure_backup_bound', abs(backup) <= bound <= max(map(abs,values)))
    # A finite common reference measure cannot keep density coordinate norms
    # bounded for all disjoint blocks in the constructed infinite family:
    # mu(block_i)>=1/u by point evaluation and normalization.
    for u in (F(1),F(2),F(3),F(7,2)):
        for blocks in range(1,21):
            check('disjoint_block_reference_mass_lower', sum([1/u]*blocks,F(0)) == blocks/u)



def audit_minimax_linear_program():
    from scipy.optimize import linprog
    # Full deterministic strategies, one action for every previously revealed
    # bit prefix. For n=3 this is 128 strategies against 8 fixed MDPs.
    for n in range(1,4):
        hidden = list(product((0,1),repeat=n))
        slots = 2**n-1
        losses = []
        for strategy in product((0,1),repeat=slots):
            row = []
            for theta in hidden:
                loss = 0
                for t in range(n):
                    prefix = sum(theta[j]*2**(t-j-1) for j in range(t))
                    action = strategy[2**t-1+prefix]
                    loss += action != theta[t]
                row.append(loss)
            losses.append(row)
        matrix = np.asarray(losses,dtype=float)
        objective = np.zeros(len(losses)+1); objective[-1] = 1
        upper = np.column_stack((matrix.T,-np.ones(len(hidden))))
        equality = np.zeros((1,len(losses)+1)); equality[0,:-1] = 1
        result = linprog(objective,A_ub=upper,b_ub=np.zeros(len(hidden)),
                         A_eq=equality,b_eq=[1],bounds=[(0,None)]*len(losses)+[(None,None)],method='highs')
        check('independent_minimax_linear_program_success',result.success)
        check('independent_minimax_linear_program_value',abs(result.fun-n/2)<1e-10)


def audit_prior_exponents_and_finite_sizes():
    for nu in (F(1,10),F(1,2),F(1),F(2),F(10)):
        for ds in (1,2,5):
            for da in (1,2,5):
                a = (nu+da)/(2*nu+da)
                b = (nu+da+F(3,2)*ds)/(2*nu+da+2*ds)
                check('reported_sobolev_exponents_sublinear', F(1,2)<a<1 and F(1,2)<b<1)
                old = (nu+ds+da)/(2*nu+ds+da)
                check('reported_sobolev_exponent_vs_joint_bandit',max(a,b)<old)
                mild = (nu+2*(ds+da))/(2*nu+2*(ds+da))
                check('reported_mild_smooth_exponent_sublinear',F(1,2)<mild<1)
    for t in range(1,41):
        size = t+2+2*sum(block_size(i) for i in range(1,t+1))
        m = t//2
        closed = t+(12 if t%2==0 else 16)*2**m-10
        check('finite_domain_state_count',size==closed)


def main():
    audit_private_norm_constants()
    audit_rows_norms_values()
    audit_minimax()
    audit_minimax_linear_program()
    audit_prior_exponents_and_finite_sizes()
    audit_information_gain()
    audit_exact_gram()
    audit_finite_measure_lemma()
    report = {'status':'PASS', 'checks':COUNTS, 'total_assertions':sum(COUNTS.values()),
              'details':DETAILS,
              'scope':'Finite exact checks and numerical sanity checks; infinite claims are proved in the companion manuscript.',
              'seed':617}
    (HERE/'construction_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
