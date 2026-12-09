import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

def F(x):
    x1, x2 = x[0], x[1]
    return 2*(x1**2) + (x2**2) - 2*x1*x2 + 2*x1 + x2

def grad_F(x):
    x1, x2 = x[0], x[1]
    return np.array([4*x1 - 2*x2 + 2, -2*x1 + 2*x2 + 1])

def rosenbrock(x):
    return 100 * (x[1] - x[0]**2)**2 + (1 - x[0])**2

def grad_rosenbrock(x):
    df_dx1 = -400 * x[0] * (x[1] - x[0]**2) - 2 * (1 - x[0])
    df_dx2 = 200 * (x[1] - x[0]**2)
    return np.array([df_dx1, df_dx2])

def svenn(phi, x0=0.0, delta=0.01):
    x = x0
    f0 = phi(x)
    x_prev, f_prev = x, f0
    x += delta
    f_curr = phi(x)
    if f_curr > f0:
        delta = -delta
        x, f_curr = x0 + delta, phi(x0 + delta)
    while f_curr < f_prev:
        delta *= 2.0
        x_prev, f_prev = x, f_curr
        x += delta
        f_curr = phi(x)
    return min(x_prev, x), max(x_prev, x)

def golden_section(phi, a, b, eps=1e-6):
    tau = (np.sqrt(5) - 1) / 2
    x1 = b - tau * (b - a)
    x2 = a + tau * (b - a)
    f1, f2 = phi(x1), phi(x2)
    while (b - a) > eps:
        if f1 <= f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - tau * (b - a)
            f1 = phi(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + tau * (b - a)
            f2 = phi(x2)
    return (a + b) / 2

def line_search(F, x, d, counters):
    def phi(h):
        counters['NF'] += 1
        return F(x + h*d)
    
    a, b = svenn(phi, 0.0, 0.01)
    return golden_section(phi, a, b, 1e-6)

def fletcher_reeves(F, grad, x0, eps=0.01, n_dim=2, verbose=True):
    x = np.array(x0, float)
    counters = {'NF': 0, 'NG': 0}
    
    g = grad(x); counters['NG'] += 1
    d = -g
    k = 0
    history_x = [x.copy()]
    
    if verbose:
        print(f"\n--- Метод Флетчера-Рівса ---")
        print(f"{'k':>2} | {'x1':>9} | {'x2':>9} | {'F(x)':>10} | {'||g||':>8} | {'d1':>8} | {'d2':>8} | {'h':>8} | {'beta':>8}")
        print("-" * 90)
    
    while np.linalg.norm(g) > eps and k < 1000:
        h = line_search(F, x, d, counters)
        
        if k == 0 and verbose:
            print(f"  [Перевірка] На k=0: d = -g? {np.allclose(d, -g)}")
            print(f"  [Перевірка] Крок h на k=0: {h:.6f}")
            
        x_new = x + h * d
        history_x.append(x_new.copy())
        
        g_new = grad(x_new); counters['NG'] += 1
        beta = (g_new @ g_new) / (g @ g)
        
        if k < 5 and verbose:
            ortho = g_new @ d
            print(f"  [Перевірка k={k}] g_new · d_old = {ortho:.2e} (має бути ~0)")
            
        if (k + 1) % n_dim == 0: 
            beta = 0.0
            
        if verbose:
            print(f"{k:>2} | {x[0]:>9.4f} | {x[1]:>9.4f} | {F(x):>10.4f} | {np.linalg.norm(g):>8.4f} | {d[0]:>8.4f} | {d[1]:>8.4f} | {h:>8.4f} | {beta:>8.4f}")
        
        d = -g_new + beta * d
        g = g_new
        x = x_new
        k += 1
        
    return x, k, np.array(history_x), counters

def anti_gradient(F, grad, x0, eps=0.01, verbose=True):
    x = np.array(x0, float)
    counters = {'NF': 0, 'NG': 0}
    g = grad(x); counters['NG'] += 1
    k = 0
    hist = [x.copy()]
    
    if verbose:
        print(f"\n--- Антиградієнт + точний пошук ---")
        print(f"{'k':>2} | {'x1':>9} | {'x2':>9} | {'F(x)':>10} | {'||g||':>8} | {'d1':>8} | {'d2':>8} | {'h':>8}")
        print("-" * 80)
    
    while np.linalg.norm(g) > eps and k < 1000:
        d = -g
        h = line_search(F, x, d, counters)
        if verbose:
            print(f"{k:>2} | {x[0]:>9.4f} | {x[1]:>9.4f} | {F(x):>10.4f} | {np.linalg.norm(g):>8.4f} | {d[0]:>8.4f} | {d[1]:>8.4f} | {h:>8.4f}")
        x = x + h * d
        hist.append(x.copy())
        g = grad(x); counters['NG'] += 1
        k += 1
    return x, k, np.array(hist), counters

def sphere_metric(F, grad, x0, h0=1.0, eps=0.01, verbose=True):
    x = np.array(x0, float)
    counters = {'NF': 0, 'NG': 0}
    Fx = F(x); counters['NF'] += 1
    h = h0
    k = 0
    hist = [x.copy()]

    while True:
        g = grad(x); counters['NG'] += 1
        if np.linalg.norm(g) <= eps:
            break
        d = -g / np.linalg.norm(g) 
        
        while True:
            xb = x + h * d
            Fb = F(xb); counters['NF'] += 1
            if Fb < Fx:
                break
            h /= 2.0
            if h < 1e-10: 
                return x, k, np.array(hist), counters
        
        x, Fx = xb, Fb
        hist.append(x.copy())
        k += 1
    return x, k, np.array(hist), counters

if __name__ == "__main__":
    os.makedirs("lab 9", exist_ok=True)
    
    print("--- Перевірка градієнта скінченними різницями ---")
    x_test = np.array([5.0, 2.0])
    h_diff = 1e-5
    g_analytic = grad_F(x_test)
    for i in range(2):
        e = np.zeros(2); e[i] = 1.0
        g_num = (F(x_test + h_diff*e) - F(x_test - h_diff*e)) / (2*h_diff)
        print(f"dF/dx{i+1}: аналітично={g_analytic[i]:.4f}, чисельно={g_num:.4f}, різниця={abs(g_analytic[i]-g_num):.2e}")

    x0 = np.array([5.0, 2.0])
    eps = 0.01
    
    x_cg, n_cg, hist_cg, c_cg = fletcher_reeves(F, grad_F, x0, eps)
    x_ag, n_ag, hist_ag, c_ag = anti_gradient(F, grad_F, x0, eps)
    x_sp, n_sp, hist_sp, c_sp = sphere_metric(F, grad_F, x0, h0=1.0, eps=eps)
    
    print("\n" + "="*85)
    print("ЗВЕДЕНА ТАБЛИЦЯ РЕЗУЛЬТАТІВ (Функція з лаби)")
    print("="*85)
    print(f"| {'Метод':<25} | {'Ітерацій':>9} | {'NF':>6} | {'N∇F':>6} | {'x*':>18} |")
    print("-" * 85)
    print(f"| {'Флетчер-Рівс':<25} | {n_cg:>9} | {c_cg['NF']:>6} | {c_cg['NG']:>6} | ({x_cg[0]:.4f}, {x_cg[1]:.4f}) |")
    print(f"| {'Антиградієнт (точн.)':<25} | {n_ag:>9} | {c_ag['NF']:>6} | {c_ag['NG']:>6} | ({x_ag[0]:.4f}, {x_ag[1]:.4f}) |")
    print(f"| {'Сферична метрика':<25} | {n_sp:>9} | {c_sp['NF']:>6} | {c_sp['NG']:>6} | ({x_sp[0]:.4f}, {x_sp[1]:.4f}) |")
    print("="*85)
    
    x1_vals = np.linspace(-3, 6, 100)
    x2_vals = np.linspace(-4, 4, 100)
    X1, X2 = np.meshgrid(x1_vals, x2_vals)
    Z = 2*X1**2 + X2**2 - 2*X1*X2 + 2*X1 + X2
        
    plt.figure(figsize=(10, 6))
    plt.contour(X1, X2, Z, levels=30, cmap="viridis", alpha=0.4)
    
    plt.plot(hist_sp[:, 0], hist_sp[:, 1], "r-.", label=f"Сферична метрика ({n_sp} іт.)", lw=1.5, alpha=0.7)
    plt.plot(hist_ag[:, 0], hist_ag[:, 1], "b--o", label=f"Антиградієнт + точний пошук ({n_ag} іт.)", lw=1.5, alpha=0.8)
    plt.plot(hist_cg[:, 0], hist_cg[:, 1], "go-", label=f"Флетчер-Рівс ({n_cg} іт.)", lw=2)
    
    plt.plot(x0[0], x0[1], "k*", ms=12, label="Старт (5, 2)")
    plt.plot(-1.5, -2.0, "rX", ms=10, label="Точний мінімум")
    
    plt.xlabel("x1"); plt.ylabel("x2")
    plt.title("Порівняння 3 траєкторій (Функція з лаби)")
    plt.legend(); plt.grid(alpha=0.3)
    plt.savefig("lab 9/Графік_траєкторій.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\n" + "="*85)
    print("ТЕСТ НА ФУНКЦІЇ РОЗЕНБРОКА (x0 = [-1.2, 1.0])")
    print("="*85)
    x0_rosen = np.array([-1.2, 1.0])
    
    x_cg_r, n_cg_r, _, c_cg_r = fletcher_reeves(rosenbrock, grad_rosenbrock, x0_rosen, eps=1e-4, verbose=False)
    
    print(f"Флетчер-Рівс на Розенброка:")
    print(f"  x* = ({x_cg_r[0]:.6f}, {x_cg_r[1]:.6f})")
    print(f"  k (ітерацій) = {n_cg_r}")
    print(f"  NF = {c_cg_r['NF']}")
    print(f"  N∇F = {c_cg_r['NG']}")
    print(f"  (Точний мінімум Розенброка: (1, 1))")