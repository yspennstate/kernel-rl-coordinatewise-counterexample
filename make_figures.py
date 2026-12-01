#!/usr/bin/env python3
"""Exact construction data and three vector-only matplotlib PDF figures.

Run: python3 make_figures.py
Dependencies: numpy, scipy, sympy, matplotlib, pypdf.
All measurements come from the stated kernel/MDP; no simulated observations.
The two comparison curves in Figure 2 are explicitly defined reference functions.
"""
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product, combinations_with_replacement
from math import log, log1p, prod, sqrt
from pathlib import Path
import csv
import json
import numpy as np
from scipy.optimize import linprog
import sympy as sp
import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
DATA = HERE / 'figure_data'
COUNTS = defaultdict(int)
BLUE, ORANGE, GREEN, PURPLE, GRAY = '#0072B2', '#D55E00', '#009E73', '#7A5195', '#555555'
plt.rcParams.update({
    'font.family': 'DejaVu Serif', 'font.size': 9,
    'mathtext.fontset': 'dejavuserif', 'axes.titlesize': 10,
    'axes.labelsize': 9, 'legend.fontsize': 7.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .65, 'lines.linewidth': 1.6,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.transparent': False,
})


def check(key, condition):
    assert condition, key
    COUNTS[key] += 1


def block_size(i):
    return 2 ** ((i + 2) // 2)


def output_powers(m):
    good, bad = [1], [2]
    j = 3
    for i in range(1, m + 1):
        b = block_size(i)
        good.extend(range(j, j+b))
        j += b
        bad.extend(range(j, j+b))
        j += b
    return good, bad


def private_powers(n):
    good, bad = output_powers(n)
    return [[i for i in range(1, n+1) for _ in (0, 1)][:n],
            [j for j in good for _ in (0, 1)][:n],
            [j for j in bad for _ in (0, 1)][:n]]


def partitions(n, limit=None):
    if n == 0:
        yield ()
        return
    for first in range(min(n, limit or n), 0, -1):
        for rest in partitions(n-first, first):
            yield (first,) + rest


def class_det(counts, powers):
    # Determinant lemma, regularization one; repeated observations are included.
    factors = [1 + Q(c, 2**(j+1)) for c, j in zip(counts, powers)]
    return prod(factors) * (1 + sum((Q(c, 2)/f for c, f in zip(counts, factors)), Q(0)))


def exact_maximum_information(nmax=32):
    powers = private_powers(nmax)
    best = []
    for q in range(3):
        table = [(Q(1), ())]
        for n in range(1, nmax+1):
            table.append(max((class_det(p, powers[q]), p) for p in partitions(n)))
            COUNTS['class_partition_optimizations'] += 1
        best.append(table)
    rows = []
    designs = {}
    for n in range(1, nmax+1):
        value, a, b = max((best[0][a][0]*best[1][b][0]*best[2][n-a-b][0], a, b)
                          for a in range(n+1) for b in range(n-a+1))
        allocation = (a, b, n-a-b)
        design = [(q, j, count) for q, allocated in enumerate(allocation)
                  for j, count in enumerate(best[q][allocated][1])]
        gamma = log(value)/2
        N = (n-1).bit_length()
        bound = (4*N+3)*log1p(n)/2 + .125
        check('global_exact_maximum_below_bound', gamma <= bound)
        rows.append([n, str(value), gamma, bound, *allocation])
        designs[n] = design
    # Independent unrestricted count-vector enumeration on top six points/class.
    # For n<=4 it contains every global optimizer after weight replacement.
    pool = [(q, j) for q in range(3) for j in range(4)]
    for n in range(1, 5):
        maximum = Q(0)
        for ids in combinations_with_replacement(range(len(pool)), n):
            counts = defaultdict(int)
            for k in ids:
                counts[pool[k]] += 1
            det = Q(1)
            for q in range(3):
                ordered = [counts[(q, j)] for j in range(4)]
                det *= class_det(ordered, powers[q][:4])
            maximum = max(maximum, det)
        check('global_optimizer_vs_unsorted_exhaustion', str(maximum) == rows[n-1][1])
    return rows, designs, powers


def spectrum(design, powers):
    points = [(q, j) for q, j, count in design for _ in range(count)]
    gram = np.array([[.5*(q == r) + (2.**(-powers[q][j]-1) if (q,j)==(r,k) else 0)
                      for r,k in points] for q,j in points])
    write_csv('gram32_exact.csv',['row','column','kernel_value_rational'],
              ((i+1,l+1,str(Q(q==r,2)+(Q(1,2**(powers[q][j]+1)) if (q,j)==(r,k) else 0)))
               for i,(q,j) in enumerate(points) for l,(r,k) in enumerate(points)))
    eig = np.linalg.eigvalsh(gram)[::-1]
    polynomials = []
    exact_regularized_det=sp.Integer(1)
    t = sp.Symbol('t')
    for q in range(3):
        group = [(j, c) for r,j,c in design if r == q]
        # Similar to the symmetric count-reduced Gram, without square roots.
        reduced = sp.Matrix([[sp.Rational(c, 2) +
                      (sp.Rational(c, 2**(powers[q][j]+1)) if i == k else 0)
                      for k,(j,c) in enumerate(group)] for i in range(len(group))])
        polynomial=reduced.charpoly(t).as_expr()
        polynomials.append(str(polynomial))
        exact_regularized_det*=(-1)**len(group)*polynomial.subs(t,-1)
    determinant=prod(class_det([c for r,j,c in design if r==q],
                              [powers[q][j] for r,j,c in design if r==q]) for q in range(3))
    check('exact_spectrum_characteristic_polynomials',
          exact_regularized_det==sp.Rational(determinant.numerator,determinant.denominator))
    check('spectrum_trace', abs(eig.sum()-np.trace(gram)) < 1e-12)
    check('spectrum_regularized_determinant', abs(sum(np.log1p(eig))/2-
                  sum(log(class_det([c for r,j,c in design if r == q],
                      [powers[q][j] for r,j,c in design if r == q])) for q in range(3))/2) < 1e-12)
    return eig, polynomials, len(points)-len(design)


def belief_value(schedule):
    models = tuple(product((0, 1), repeat=max(schedule, default=-1)+1))
    @lru_cache(None)
    def solve(t, possible):
        if t == len(schedule):
            return Q(0)
        options = []
        for action in (0, 1):
            branches = defaultdict(list)
            cost = Q(0)
            for bits in possible:
                correct = action == bits[schedule[t]]
                cost += Q(not correct, len(possible))
                branches[correct].append(bits)
            options.append(cost + sum((Q(len(b),len(possible))*solve(t+1, tuple(b))
                                       for b in branches.values()), Q(0)))
        return min(options)
    return solve(0, models)


def minimax_game(schedule):
    contexts = sorted(set(schedule))
    models = list(product((0, 1), repeat=len(contexts)))
    seen, slots = [], []
    for t, context in enumerate(schedule):
        slots.extend((t, tuple(zip(seen, bits))) for bits in product((0,1), repeat=len(seen)))
        if context not in seen:
            seen.append(context)
    ix = {slot:j for j,slot in enumerate(slots)}
    strategies = list(product((0,1), repeat=len(slots)))
    losses = []
    for strategy in strategies:
        row = []
        for model in models:
            theta, known, loss = dict(zip(contexts,model)), {}, 0
            for t, context in enumerate(schedule):
                loss += strategy[ix[(t,tuple(known.items()))]] != theta[context]
                known[context] = theta[context]
            row.append(loss)
        losses.append(row)
    matrix = np.asarray(losses, dtype=float)
    result = linprog(np.r_[np.zeros(len(strategies)),1.],
                     A_ub=np.c_[matrix.T,-np.ones(len(models))], b_ub=np.zeros(len(models)),
                     A_eq=[np.r_[np.ones(len(strategies)),0.]], b_eq=[1.],
                     bounds=[(0,None)]*len(strategies)+[(None,None)],method='highs')
    exact = Q(len(contexts),2)
    check('minimax_LP_numerical_value', result.success and abs(result.fun-float(exact)) < 1e-12)
    for row in losses:
        check('minimax_LP_exact_dual', Q(sum(row),len(models)) >= exact)
    selected = []
    for coins in models:
        guesses = dict(zip(contexts,coins))
        policy = tuple(dict(known).get(schedule[t],guesses[schedule[t]]) for t,known in slots)
        selected.append(strategies.index(policy))
    for j in range(len(models)):
        check('minimax_LP_exact_primal', Q(sum(losses[i][j] for i in selected),len(selected)) == exact)
    return {'schedule':schedule,'D':len(contexts),'strategies':len(strategies),
            'models':len(models),'exact_value':str(exact),'solver_value':result.fun}


def finite_norms(m):
    good,bad = output_powers(m)
    # Two actions per output state, each inverse diagonal 2/lambda.
    Sg, Sb = (4*sum(2**j for j in indices) for indices in (good,bad))
    B = 2**(m+1)-2
    context_one = Q(8*B,2+4*B)
    good_one, bad_one = Q(2*Sg,2+Sg), Q(2*Sb,2+Sb)
    backup = B + Q(B,1+2*B) + good_one
    column = context_one+bad_one
    check('finite_backup_orthogonal_lower', backup >= B)
    check('finite_coordinate_bound', column <= 4)
    check('finite_reward_bound', good_one <= 2)
    states = m+2+2*sum(block_size(i) for i in range(1,m+1))
    return [m,states,str(backup),str(good_one),str(column),sqrt(backup),sqrt(good_one),sqrt(column),sqrt(B)]


def verify_finite_norm_formulas():
    # Direct exact Gram solves on small domains, independently of rank-one inversion.
    for m in range(1,4):
        good,bad=output_powers(m)
        groups=[[(i,a) for i in range(1,m+1) for a in (0,1)],
                [(j,a) for j in good for a in (0,1)],
                [(j,a) for j in bad for a in (0,1)]]
        def energy(group,values):
            gram=sp.Matrix([[sp.Rational(1,2)+(sp.Rational(1,2**(j+1)) if r==c else 0)
                       for c,(j,a) in enumerate(group)] for r in range(len(group))])
            v=sp.Matrix(values)
            return (v.T*gram.inv()*v)[0]
        context=energy(groups[0],[int(a==0) for i,a in groups[0]])
        g=energy(groups[1],[1]*len(groups[1]))
        b=energy(groups[2],[1]*len(groups[2]))
        c=energy(groups[0],[1]*len(groups[0]))
        row=finite_norms(m)
        for kind,actual,expected in [('backup',context+g,row[2]),('V',g,row[3]),('column',c+b,row[4])]:
            exact=Q(expected)
            check('finite_norm_direct_Gram_'+kind,actual==sp.Rational(exact.numerator,exact.denominator))


def write_csv(name, header, rows):
    with (DATA/name).open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(header); writer.writerows(rows)


def style(ax):
    ax.grid(True, which='major', color='#DDDDDD', linewidth=.5)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(HERE/name, format='pdf', bbox_inches='tight', pad_inches=.08,
                metadata={'Title':name.removesuffix('.pdf').replace('_',' '),
                          'Author':'Yitzchak Shmalo','Creator':'matplotlib; exact construction data'})
    plt.close(fig)


def main():
    DATA.mkdir(exist_ok=True)
    print('Computing exact global maximum information gain through n=32...',flush=True)
    ig, designs, powers = exact_maximum_information()
    eig, polynomials, zeros = spectrum(designs[32],powers)
    write_csv('information_gain.csv',['n','exact_maximum_det_I_plus_K','gamma_n','proved_bound','n_context','n_good','n_bad'],ig)
    write_csv('gram_spectrum.csv',['eigenvalue_index','eigenvalue_float'],enumerate(eig,1))
    (DATA/'maximizing_designs.json').write_text(json.dumps(designs,indent=2)+'\n')
    (DATA/'exact_spectrum.json').write_text(json.dumps({'n':32,'class_characteristic_polynomials':polynomials,
                                                     'additional_zero_multiplicity':zeros},indent=2)+'\n')
    print('Checking all 1093 feedback trees and eight minimax games...',flush=True)
    trees=[]
    for n in range(7):
        for schedule in product(range(3),repeat=n):
            value=belief_value(schedule)
            check('exact_feedback_tree',value == Q(len(set(schedule)),2))
            trees.append([','.join(map(str,schedule)),n,len(set(schedule)),str(value)])
    games=[minimax_game(s) for s in ((),(0,),(0,1),(0,1,2),(0,0),(0,1,0),(0,0,1),(0,0,0))]
    write_csv('feedback_trees.csv',['schedule','T','D_T','exact_value_in_units_H_minus_1'],trees)
    (DATA/'minimax_games.json').write_text(json.dumps(games,indent=2)+'\n')
    norms=[finite_norms(m) for m in range(1,17)]
    verify_finite_norm_formulas()
    write_csv('finite_norms.csv',['m','state_count','backup_norm_squared_exact','V_norm_squared_exact',
             'max_column_norm_squared_exact','backup_norm','V_norm','max_column_norm','contrast_lower_norm'],norms)
    coordinate=[(i,str(Q(2**(i+1),block_size(i)**2))) for i in range(1,201)]
    for _,v in coordinate:
        check('exact_infinite_private_coordinate_norm', Q(v) in (Q(1),Q(1,2)))
    write_csv('coordinate_norms.csv',['i','block_column_squared_norm'],coordinate)

    fig,axes=plt.subplots(1,3,figsize=(7.5,2.65),layout='constrained',gridspec_kw={'width_ratios':[1,1.25,1]})
    ax=axes[0]; positive=eig[:len(eig)-zeros]
    ax.semilogy(range(1,len(positive)+1),positive,'o-',color=BLUE,ms=3)
    ax.set(title='(a) Maximizing Gram spectrum',xlabel='Positive eigenvalue index',ylabel='Eigenvalue')
    ax.text(.96,.96,f'$n=32$\n{zeros} exact zero eigenvalues',ha='right',va='top',transform=ax.transAxes,fontsize=7)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=4))
    ax=axes[1]; n=np.array([r[0] for r in ig])
    ax.plot(n,[r[3] for r in ig],color=ORANGE,ls='--',label='Proved polylog bound')
    ax.plot(n,[r[2] for r in ig],color=BLUE,label=r'Exact maximum $\gamma_n$')
    ax.set(title='(b) Global information gain',xlabel='Observations $n$',ylabel='Information gain (natural log)')
    ax.legend(loc='upper left',frameon=False)
    ax=axes[2]
    labels=['Zero','Block\neven $i$','Block\nodd $i$','$g_\pm$','$c+g_-$']
    vals=[0,sqrt(.5),1,sqrt(2),2]
    ax.bar(range(5),vals,color=[GRAY,BLUE,BLUE,GREEN,PURPLE],width=.64)
    ax.axhline(2,color=ORANGE,ls='--',lw=1)
    ax.set(xticks=range(5),xticklabels=labels,ylim=(0,2.3),title='(c) All coordinate types',ylabel=r'Exact full-domain RKHS norm')
    ax.tick_params(axis='x',labelsize=6.8)
    for a in axes: style(a)
    save(fig,'fig1_kernel_eigenvalues_and_info_gain.pdf')

    fig,axes=plt.subplots(1,2,figsize=(7.5,3.0),layout='constrained',gridspec_kw={'width_ratios':[1.55,1]})
    ax=axes[0]; T=np.arange(1,10001)
    fresh=T/2; sparse=np.ceil(np.sqrt(T))/2; cycle=np.minimum(T,8)/2
    ax.loglog(T,fresh,color=ORANGE,label=r'Fresh: $D_T=T$; linear lower bound')
    ax.plot(T[::800],fresh[::800],'o',color=ORANGE,ms=3,mfc='white')
    ax.loglog(T,sparse,color=GREEN,label=r'Schedule $i_t=\lceil\sqrt{t}\rceil$: $D_T/2$')
    ax.loglog(T,cycle,color=PURPLE,label=r'Eight cycling contexts: $D_T/2$')
    ax.loglog(T,np.sqrt(T),color=GRAY,ls=':',label=r'Reference $\sqrt{T}$')
    ax.loglog(T,np.sqrt(T)*np.log1p(T),color=BLUE,ls='--',label=r'Reference $\sqrt{T}\log(1+T)$')
    ax.set(title='(a) Exact regret across prescribed schedules',xlabel='Episodes $T$',ylabel=r'Minimax expected regret / $(H-1)$')
    ax.legend(loc='upper left',frameon=False,fontsize=6.7)
    write_csv('regret_curves.csv',['T','fresh_exact','sqrt_context_schedule_exact','eight_cycle_exact','sqrt_T_reference','sqrt_T_log1p_T_reference'],
              zip(T,fresh,sparse,cycle,np.sqrt(T),np.sqrt(T)*np.log1p(T)))
    ax=axes[1]; D=np.arange(4)
    ax.plot(D,D/2,color=BLUE,label=r'Exact identity $D_T/2$')
    ax.scatter(D,D/2,s=75,facecolors='none',edgecolors=GREEN,marker='s',label='1093 exact feedback trees',zorder=3)
    ax.scatter([g['D'] for g in games],[float(Q(g['exact_value'])) for g in games],s=30,color=ORANGE,marker='x',label='8 LPs + rational certificates',zorder=4)
    ax.text(.04,.93,'Fresh 3-context game:\n128 strategies, 8 fixed models',va='top',transform=ax.transAxes,fontsize=7)
    ax.set(title='(b) Independent finite-game checks',xlabel='Distinct contexts $D_T$',ylabel=r'Exact regret / $(H-1)$',xticks=D,ylim=(-.06,1.95))
    ax.legend(loc='lower right',frameon=False,fontsize=6.5)
    for a in axes: style(a)
    save(fig,'fig2_minimax_regret_vs_fresh_contexts.pdf')

    fig,axes=plt.subplots(1,2,figsize=(7.5,2.9),layout='constrained')
    m=np.arange(1,17); backup=np.array([r[5] for r in norms]); vnorm=np.array([r[6] for r in norms]); pnorm=np.array([r[7] for r in norms])
    ax=axes[0]
    ax.semilogy(m,backup,'o-',ms=3,color=ORANGE,label=r'Exact $\|P_1V\|_{\mathcal{H}_{k_m}}$')
    ax.semilogy(m,[r[8] for r in norms],ls='--',color=BLUE,label=r'Proved $\sqrt{2^{m+1}-2}$ lower bound')
    ax.semilogy(m,vnorm,color=GREEN,label=r'Exact $\|V\|_{\mathcal{H}_{k_m}}\leq\sqrt{2}$')
    ax.set(title='(a) Bellman expectation leaves the RKHS',xlabel='Retained contexts $m$',ylabel='Restricted RKHS norm',xticks=[1,4,8,12,16])
    ax.set_title('(a) Bellman expectation leaves the RKHS',y=1.24)
    ax.legend(loc='upper left',frameon=False,fontsize=7)
    ax=axes[1]
    ax.plot(m,pnorm,'o-',ms=3,color=PURPLE,label=r'Exact largest transition norm $\leq2$')
    ax.plot(m,vnorm,color=GREEN,label=r'Exact reward / $V$ norm $\leq\sqrt{2}$')
    ax.plot(m,np.full(16,.75),color=BLUE,ls=':',label=r'Largest kernel diagonal $=3/4$')
    ax.plot(m,np.full(16,.5),color=ORANGE,ls='--',label=r'Exact minimax regret / $[(H-1)m]=1/2$')
    ax.set(title='(b) Finite domains retain bounded controls',xlabel='Retained contexts $m$',ylabel='Value of the indicated quantity',xticks=[1,4,8,12,16],ylim=(.3,2.35))
    sec=ax.secondary_xaxis('top'); sec.set_xticks([1,4,8,12,16]); sec.set_xticklabels([str(norms[i-1][1]) for i in [1,4,8,12,16]])
    sec.set_xlabel(r'Actual finite state count $M=|\mathcal{S}_m|$',fontsize=8)
    for y,label,color in [(2.06,r'Transition norm $\leq 2$',PURPLE),
                          (1.48,r'Reward / $V$ norm $\leq\sqrt{2}$',GREEN),
                          (.81,r'Kernel diagonal $=3/4$',BLUE),
                          (.56,r'Regret / $[(H-1)m]=1/2$',ORANGE)]:
        ax.text(2,y,label,color=color,fontsize=7,va='bottom')
    for a in axes: style(a)
    save(fig,'fig3_bellman_rkhs_escape_and_finite_restrictions.pdf')

    from pypdf import PdfReader
    for path in sorted(HERE.glob('fig[123]_*.pdf')):
        pages=PdfReader(path).pages
        check('vector_pdf_single_page',len(pages)==1)
        for page in pages:
            check('vector_pdf_no_images',len(page.images)==0)
    report={'status':'PASS','checks':dict(COUNTS),'total_assertions':sum(COUNTS.values()),
            'information_gain_max_n':32,'exact_feedback_trees':1093,'minimax_games':games,
            'scope':'Exact finite data and rational certificates supplement the analytical proofs; reference curves are not algorithm measurements.',
            'versions':{'numpy':np.__version__,'matplotlib':matplotlib.__version__}}
    (HERE/'figure_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
