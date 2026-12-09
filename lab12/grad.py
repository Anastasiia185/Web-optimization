import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

def F(x):
    x1, x2 = x
    return 2*x1**2 + x2**2 - 2*x1*x2 + 2*x1 + x2

def gradF(x):
    x1, x2 = x
    return np.array([4*x1 - 2*x2 + 2, 2*x2 - 2*x1 + 1], dtype=float)

def project_point(x, a, b):
    g = a @ x - b
    return x - (g / (a @ a)) * a

def swann(f, a0, d0, hmax=np.inf):
    a, fa = 0.0, f(0.0)
    b = a + d0
    if b > hmax: b = hmax
    fb = f(b)
    if fb >= fa:
        a, b = b, a
        fa, fb = fb, fa
        d0 = -d0
    for _ in range(200):
        c = b + d0
        if c > hmax: c = hmax
        fc = f(c)
        if fc >= fb or c >= hmax:
            break
        a, fa = b, fb
        b, fb = c, fc
        d0 *= 2
    return min(a, b), max(a, b)

def golden(f, a, b, eps=1e-6, maxit=200):
    phi_ = (np.sqrt(5) - 1) / 2
    c = b - phi_ * (b - a)
    d = a + phi_ * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(maxit):
        if abs(b - a) < eps: break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi_ * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi_ * (b - a)
            fd = f(d)
    return (a + b) / 2

def rosen(F, gradF, A, b, x0, eps=0.01, verbose=True, max_print=5):
    A = np.array(A, dtype=float); b = np.array(b, dtype=float)
    x = np.array(x0, dtype=float)

    g0 = A @ x - b
    if np.any(g0 > 1e-12):
        j = int(np.argmax(g0))
        x = project_point(x, A[j], b[j])
        if verbose:
            print(f"  [Крок 0] Проєкція старту -> {np.round(x, 4)}, g={np.round(A@x - b, 4)}")

    NF = 0; NVF = 0
    def Fcount(z):
        nonlocal NF; NF += 1; return F(z)
    def gcount(z):
        nonlocal NVF; NVF += 1; return gradF(z)

    I = [j for j in range(len(b)) if abs(A[j] @ x - b[j]) < 1e-9]
    log = []
    k = 0
    while True:
        if I:
            AI = A[I]
            P = np.eye(2) - AI.T @ np.linalg.solve(AI @ AI.T, AI)
        else:
            P = np.eye(2)
        gr = gcount(x)
        d = -P @ gr
        log.append(dict(k=k, x=x.copy(), I=list(I), d=d.copy(),
                        hmax=None, h=None, F=Fcount(x), NF=NF, NVF=NVF))
        
        if verbose and (k < max_print):
            print(f"k={k}: x={np.round(x, 4)}, I={I}, d={np.round(d, 4)}, ||d||={np.linalg.norm(d):.4g}")

        if np.linalg.norm(d) <= eps:
            if I:
                AI = A[I]
                u = -np.linalg.solve(AI @ AI.T, AI @ gr)
            else:
                u = np.array([])
            
            if verbose:
                if k >= max_print: print("  ...")
                print(f"k={k} (ФІНАЛ): x={np.round(x, 4)}, d≈0, u={np.round(u, 4)}")
            
            if u.size == 0 or np.all(u >= -1e-10):
                log[-1]['u'] = u
                return x, {'F': Fcount(x), 'lambda': u, 'NF': NF, 'NVF': NVF,
                           'k': k, 'log': log, 'stopped': 'optimal'}
            jmin = int(np.argmin(u))
            I.pop(jmin)
            if verbose:
                print(f"  -> Відпускаємо стіну I[{jmin}], I={I}")
            continue

        hmax = np.inf
        jbar = None
        for j in range(len(b)):
            if j in I: continue
            aj_d = A[j] @ d
            if aj_d > 1e-12:
                hj = (b[j] - A[j] @ x) / aj_d
                if hj < hmax:
                    hmax = hj; jbar = j
        log[-1]['hmax'] = hmax
        
        phi = lambda h: (np.inf if h > hmax else F(x + h * d))
        a_s, b_s = swann(phi, 0.0, 0.01, hmax)
        h = golden(phi, a_s, b_s, eps=1e-6)
        log[-1]['h'] = h
        if verbose and k < max_print:
            print(f"  hmax={hmax:.4g}, h*={h:.4f}, F_new={F(x + h * d):.4f}")

        x = x + h * d
        if jbar is not None and abs(h - hmax) < 1e-9:
            I.append(jbar)
        k += 1

if __name__ == "__main__":
    os.makedirs('lab12', exist_ok=True)
    
    print("=" * 70)
    print("ПРОГІН 1: Обмеження x1>=1, старт (5;2)")
    print("=" * 70)
    A1 = [(-1, 0)]; b1 = [-1]
    x1, r1 = rosen(F, gradF, A1, b1, (5, 2))

    print("\n" + "=" * 70)
    print("ПРОГІН 2: Обмеження x1>=1, x2<=0, старт (5;2)")
    print("=" * 70)
    A2 = [(-1, 0), (0, 1)]; b2 = [-1, 0]
    x2, r2 = rosen(F, gradF, A2, b2, (5, 2))

    print("\n" + "=" * 70)
    print("ПРОГІН 3: Стіни 1 і 3 (x1>=1, x2>=-3), старт у куті (1;-3)")
    print("=" * 70)
    A3 = [(-1, 0), (0, -1)]; b3 = [-1, 3] 
    x3, r3 = rosen(F, gradF, A3, b3, (1, -3))

    print("\n" + "=" * 70)
    print("ПРОГІН 4: Другий старт усередині (7;-6) з тими ж стінами 1 і 3")
    print("=" * 70)
    x4, r4 = rosen(F, gradF, A3, b3, (7, -6))

    print("\n" + "=" * 70)
    print("ПРОГІН 5: З колом (R=4) — Проєкція на межу")
    print("=" * 70)
    def project_circle(x):
        norm = np.linalg.norm(x)
        if norm < 4.0:
            return x * (4.0 / norm)
        return x
        
    x_start_c = np.array([5.0, 1.0])
    x_proj = project_circle(x_start_c)
    print(f"Старт: {x_start_c} (зовні кола)")
    print(f"Після проєкції на коло R=4: {np.round(x_proj, 4)}")
    print("\n" + "=" * 85)
    print("ПОРІВНЯННЯ З ЛР 11 (Метод штрафних функцій vs Метод Розена)")
    print("=" * 85)
    print(f"{'Метод':<30} | {'x*':<15} | {'F*':<10} | {'Порушення':<12} | {'NF':<6} | {'N∇F':<5}")
    print("-" * 85)
    print(f"{'Розен (Прогін 2, стіни 1+2)':<30} | {np.round(x2, 4)} | {r2['F']:.4f}     | 0 (точно)    | {r2['NF']:<6} | {r2['NVF']:<5}")
    print(f"{'Розен (Прогін 3, стіни 1+3)':<30} | {np.round(x3, 4)} | {r3['F']:.4f}     | 0 (точно)    | {r3['NF']:<6} | {r3['NVF']:<5}")
    print(f"{'Штраф (ЛР11, r=10^4)':<30} | (2.4990; 1.5004)  | 22.993     | 5.7e-4       | 405    | 19")
    print("-" * 85)

    print("\n" + "=" * 85)
    print("ПЕРЕВІРКА ∇F = -Aᵀu ДЛЯ ПРОГОНУ 3")
    print("=" * 85)
    gr3 = gradF(x3)
    u3 = r3['lambda']
    A3_arr = np.array(A3)
    A_active = A3_arr[[0]] 
    rhs = -A_active.T @ u3
    print(f"∇F({np.round(x3, 4)}) = {np.round(gr3, 4)}")
    print(f"-Aᵀu = {np.round(rhs, 4)}")
    print(f"Перевірка: {np.allclose(gr3, rhs)}")

    x1g = np.linspace(-2, 8, 400)
    x2g = np.linspace(-5, 4, 400)
    X1, X2 = np.meshgrid(x1g, x2g)
    Z = 2*X1**2 + X2**2 - 2*X1*X2 + 2*X1 + X2

    fig, ax = plt.subplots(figsize=(10, 7))
    cs = ax.contour(X1, X2, Z, levels=40, cmap='viridis', linewidths=0.7)
    ax.clabel(cs, inline=True, fontsize=7, fmt='%.0f')

    xx = np.array([-2, 8])
    ax.plot(xx, np.zeros_like(xx), 'r-', lw=2, label='x₂ = 0')
    ax.plot(xx, -3*np.ones_like(xx), 'r-', lw=2, label='x₂ = -3')
    ax.axvline(1, color='r', lw=2, label='x₁ = 1')
    ax.fill_between([1, 8], 0, 4, color='red', alpha=0.07)

    def traj(r, color, label):
        pts = np.array([l['x'] for l in r['log']])
        ax.plot(pts[:, 0], pts[:, 1], 'o-', color=color, lw=1.8, ms=5, label=label)

    traj(r1, 'tab:blue', 'Розен 1: x₁≥1')
    traj(r2, 'tab:orange', 'Розен 2: x₁≥1, x₂≤0')
    traj(r3, 'tab:green', 'Розен 3: x₁≥1, x₂≥-3 (кут)')
    traj(r4, 'tab:purple', 'Розен 4: старт (7;-6)')

    ax.plot(*x1, 'k*', ms=16, label=f'x* = ({x1[0]:.4g}; {x1[1]:.4g})')

    theta = np.linspace(0, 2*np.pi, 300)
    ax.plot(4*np.cos(theta), 4*np.sin(theta), 'k--', lw=1, label='Коло R=4')
    
    x_r11 = [np.array([5.0, 2.0]), np.array([3.0, 1.5]), np.array([2.5, 1.5])]
    ax.plot([p[0] for p in x_r11], [p[1] for p in x_r11], 'm--s', label='Штраф ЛР11 x(r)')

    ax.set_xlabel('x₁'); ax.set_ylabel('x₂')
    ax.set_title('Метод Розена — варіант 16 (Порівняння)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='upper left')
    plt.tight_layout()
    plt.savefig('lab12/rosen_variant16.png', dpi=150)
    plt.close()