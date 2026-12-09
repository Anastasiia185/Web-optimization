import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

def F(x):
    x1, x2 = x[0], x[1]
    return 2*(x1**2) + (x2**2) - 2*x1*x2 + 2*x1 + x2

def G(x):
    x1, x2 = x[0], x[1]
    return abs(x1 - 1) + abs(x2 + 2) + abs(x1 - x2)

def rosenbrock(x):
    return 100 * (x[1] - x[0]**2)**2 + (1 - x[0])**2

def hooke_jeeves(F, x0, delta0, eps, max_print=10):
    counters = {'nF': 0}
    
    def Feval(x):
        counters['nF'] += 1
        return F(x)
    
    def explore(y, Fy, delta):
        z = y.copy()
        Fz = Fy
        for i in range(len(z)):
            t_plus = z.copy()
            t_plus[i] += delta
            F_plus = Feval(t_plus)
            if F_plus < Fz:
                z, Fz = t_plus, F_plus
                continue
            
            t_minus = z.copy()
            t_minus[i] -= delta
            F_minus = Feval(t_minus)
            if F_minus < Fz:
                z, Fz = t_minus, F_minus
        return z, Fz

    base = np.array(x0, dtype=float)
    Fb = Feval(base)
    y = base.copy()
    Fy = Fb
    delta = delta0
    k = 0
    from_pattern = False
    
    history_base = [base.copy()]
    
    print(f"{'k':>2} | {'Дія':<25} | {'Звідки':>12} | {'F':>8} | {'Delta':>6} | {'Куди':>12} | {'F':>8} | {'проб':>4} | {'N_F':>4}")
    print("-" * 115)
    
    while True:
        old_nF = counters['nF']
        z, Fz = explore(y, Fy, delta)
        probs = counters['nF'] - old_nF
        
        should_print = (k < max_print) or (max_print == -1)
        
        if Fz < Fb:
            new_y = z + (z - base)
            F_new_y = Feval(new_y)
            
            if should_print:
                print(f"{k:>2} | {'нова база -> зразок':<25} | ({base[0]:>4.1f};{base[1]:>4.1f}) | {Fb:>8.4f} | {delta:>6.2f} | ({new_y[0]:>4.1f};{new_y[1]:>4.1f}) | {F_new_y:>8.4f} | {probs:>4} | {counters['nF']:>4}")
            
            base, Fb = z, Fz
            y, Fy = new_y, F_new_y
            from_pattern = True
            k += 1
            history_base.append(base.copy())
            
        elif from_pattern:
            if should_print:
                print(f"{k:>2} | {'повернення в базу':<25} | ({y[0]:>4.1f};{y[1]:>4.1f}) | {Fy:>8.4f} | {delta:>6.2f} | {'--':>12} | {'--':>8} | {probs:>4} | {counters['nF']:>4}")
            y, Fy = base.copy(), Fb
            from_pattern = False
            
        else:
            delta /= 2.0
            if should_print:
                print(f"{k:>2} | {'дроблення Delta':<25} | ({base[0]:>4.1f};{base[1]:>4.1f}) | {Fb:>8.4f} | {delta:>6.2f} | {'--':>12} | {'--':>8} | {probs:>4} | {counters['nF']:>4}")
            
            if delta < eps:
                if not should_print: 
                    print(f"{k:>2} | {'дроблення Delta':<25} | ({base[0]:>4.1f};{base[1]:>4.1f}) | {Fb:>8.4f} | {delta:>6.2f} | {'--':>12} | {'--':>8} | {probs:>4} | {counters['nF']:>4}")
                print("-" * 115)
                print(f"СТОП: Delta = {delta:.4f} < eps = {eps}")
                break
            y, Fy = base.copy(), Fb
            
    return base, Fb, np.array(history_base), counters['nF']

def sphere_metric(F, grad, x0, h0=1.0, eps=0.01):
    x = np.array(x0, float)
    counters = {'NF': 0, 'NG': 0}
    Fx = F(x); counters['NF'] += 1
    h = h0
    k = 0
    while True:
        g = grad(x); counters['NG'] += 1
        if np.linalg.norm(g) <= eps: break
        d = -g / np.linalg.norm(g) 
        while True:
            xb = x + h * d
            Fb = F(xb); counters['NF'] += 1
            if Fb < Fx: break
            h /= 2.0
            if h < 1e-10: return x, k, counters
        x, Fx = xb, Fb
        k += 1
    return x, k, counters

def fletcher_reeves(F, grad, x0, eps=0.01):
    x = np.array(x0, float)
    counters = {'NF': 0, 'NG': 0}
    g = grad(x); counters['NG'] += 1
    d = -g
    k = 0
    while np.linalg.norm(g) > eps and k < 100:
        h = 0.01
        while F(x + h*d) >= F(x) and h > 1e-10:
            h /= 2.0
            counters['NF'] += 1
        counters['NF'] += 1
        
        x = x + h * d
        g_new = grad(x); counters['NG'] += 1
        beta = (g_new @ g_new) / (g @ g)
        if (k + 1) % 2 == 0: beta = 0.0
        d = -g_new + beta * d
        g = g_new
        k += 1
    return x, k, counters

if __name__ == "__main__":
    os.makedirs("lab 10", exist_ok=True)
    
    x0 = np.array([5.0, 2.0])
    eps = 0.01
    
    print("="*115)
    print(" ЗАПУСК 1: Delta0 = 1.0")
    print("="*115)
    x_opt, F_opt, hist1, nF1 = hooke_jeeves(F, x0, delta0=1.0, eps=eps, max_print=10)
    print(f"\nРезультат: x* = ({x_opt[0]:.4f}, {x_opt[1]:.4f}), F* = {F_opt:.6f}")
    print(f"Всього обчислень F (N_F): {nF1}")

    print("\n" + "="*115)
    print(" ЗАПУСК 2: Delta0 = 0.7")
    print("="*115)
    x_opt2, F_opt2, hist2, nF2 = hooke_jeeves(F, x0, delta0=0.7, eps=eps, max_print=10)
    print(f"\nРезультат: x* = ({x_opt2[0]:.4f}, {x_opt2[1]:.4f}), F* = {F_opt2:.6f}")
    print(f"Всього обчислень F (N_F): {nF2}")

    print("\n" + "="*115)
    print(" ТЕСТ НА НЕГЛАДКІЙ ФУНКЦІЇ G(x) = |x1-1| + |x2+2| + |x1-x2| (Старт: [0, 0])")
    print("="*115)
    x0_g = np.array([0.0, 0.0])
    x_opt_g, F_opt_g, hist_g, nF_g = hooke_jeeves(G, x0_g, delta0=1.0, eps=0.001, max_print=10)
    print(f"\nРезультат (G): x* = ({x_opt_g[0]:.4f}, {x_opt_g[1]:.4f}), G* = {F_opt_g:.6f}")
    print(f"Всього обчислень (N_F): {nF_g}")

    print("\n" + "="*115)
    print(" ТЕСТ НА ФУНКЦІЇ РОЗЕНБРОКА (Старт: [-1.2, 1.0])")
    print("="*115)
    x0_r = np.array([-1.2, 1.0])
    x_opt_r, F_opt_r, hist_r, nF_r = hooke_jeeves(rosenbrock, x0_r, delta0=0.5, eps=0.001, max_print=5)
    print(f"\nРезультат (Розенброк): x* = ({x_opt_r[0]:.4f}, {x_opt_r[1]:.4f}), F* = {F_opt_r:.6f}")
    print(f"Всього обчислень (N_F): {nF_r}")

    print("\n" + "="*90)
    print("ЗВЕДЕНА ТАБЛИЦЯ (Функція F = 2x1^2 + x2^2 - 2x1x2 + 2x1 + x2)")
    print("="*90)
    
    def grad_F(x):
        return np.array([4*x[0] - 2*x[1] + 2, -2*x[0] + 2*x[1] + 1])
    
    x_sp, k_sp, c_sp = sphere_metric(F, grad_F, x0, h0=1.0, eps=eps)
    x_cg, k_cg, c_cg = fletcher_reeves(F, grad_F, x0, eps=eps)
    
    print(f"| {'Метод':<25} | {'Ітерацій':>9} | {'NF':>6} | {'x*':>18} |")
    print("-" * 68)
    print(f"| {'Хук-Дживс (Delta0=1.0)':<25} | {'-':>9} | {nF1:>6} | ({x_opt[0]:.4f}, {x_opt[1]:.4f}) |")
    print(f"| {'Хук-Дживс (Delta0=0.7)':<25} | {'-':>9} | {nF2:>6} | ({x_opt2[0]:.4f}, {x_opt2[1]:.4f}) |")
    print(f"| {'Сферична метрика':<25} | {k_sp:>9} | {c_sp['NF']:>6} | ({x_sp[0]:.4f}, {x_sp[1]:.4f}) |")
    print(f"| {'Флетчер-Рівс (спрощ.)':<25} | {k_cg:>9} | {c_cg['NF']:>6} | ({x_cg[0]:.4f}, {x_cg[1]:.4f}) |")
    print("="*90)

    x1_vals = np.linspace(-3, 6, 100)
    x2_vals = np.linspace(-4, 3, 100)
    X1, X2 = np.meshgrid(x1_vals, x2_vals)
    Z = 2*X1**2 + X2**2 - 2*X1*X2 + 2*X1 + X2
        
    plt.figure(figsize=(10, 6))
    plt.contour(X1, X2, Z, levels=30, cmap="viridis", alpha=0.5)
    plt.plot(hist1[:, 0], hist1[:, 1], "ro-", label=f"Хук-Дживс (Delta0=1.0)", lw=2)
    plt.plot(hist2[:, 0], hist2[:, 1], "bs--", label=f"Хук-Дживс (Delta0=0.7)", alpha=0.7, lw=1.5)
    plt.plot(x0[0], x0[1], "k*", ms=12, label="Старт (5, 2)")
    plt.plot(-1.5, -2.0, "rX", ms=10, label="Точний мінімум")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("Траєкторії методу Хука-Дживса (Функція F)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("lab 10/trajectories.png", dpi=150, bbox_inches="tight")
    plt.close()