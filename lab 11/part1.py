import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

def F(x):
    return 2*x[0]**2 + x[1]**2 - 2*x[0]*x[1] + 2*x[0] + x[1]

def grad_F(x):
    return np.array([4*x[0] - 2*x[1] + 2, -2*x[0] + 2*x[1] + 1])

def g(x):
    return 1.0 - x[0]

def grad_g(x):
    return np.array([-1.0, 0.0])

def line_search_safe(phi, d_phi_0, h_init=1.0, c=0.5, max_iter=50):
    """
    Простий лінійний пошук з дробленням кроку. 
    Гарантує, що функція не вибухне.
    """
    h = h_init
    f0 = phi(0.0)
    
    for _ in range(max_iter):
        x_new = h
        f_new = phi(x_new)
        
        if np.isnan(f_new) or np.isinf(f_new) or f_new > f0:
            h *= c
            continue
            
        return h
        
    return h

def fletcher_reeves(F_func, grad_func, x0, eps=0.01):
    x = np.array(x0, float)
    counters = {'NF': 0, 'NG': 0}
    
    g_val = grad_func(x)
    counters['NG'] += 1
    d = -g_val
    k = 0
    
    while np.linalg.norm(g_val) > eps and k < 200:
        def phi(h):
            counters['NF'] += 1
            return F_func(x + h * d)
            
        h = line_search_safe(phi, d_phi_0=None, h_init=1.0)
        
        x_new = x + h * d
        
        if np.any(np.isnan(x_new)) or np.any(np.isinf(x_new)):
            h = 1e-5
            x_new = x + h * d
            
        g_new = grad_func(x_new)
        counters['NG'] += 1
        
        beta_numerator = g_new @ g_new
        beta_denominator = g_val @ g_val
        
        if beta_denominator < 1e-15 or np.isnan(beta_numerator) or np.isnan(beta_denominator):
            beta = 0.0
        else:
            beta = beta_numerator / beta_denominator
            
        if (k + 1) % 2 == 0: 
            beta = 0.0
            
        d = -g_new + beta * d
        g_val = g_new
        x = x_new
        k += 1
        
    return x, k, counters

if __name__ == "__main__":
    os.makedirs("lab 11", exist_ok=True)
    
    x0 = np.array([5.0, 2.0])
    r0, c = 1.0, 10.0
    eps_inner = 0.001  
    
    print("="*110)
    print("ЧАСТИНА 1")
    print("="*110)
    print(f"{'k':>2} | {'r':>8} | {'x(r)':>16} | {'ітер':>4} | {'NΦ':>4} | {'F(x)':>8} | {'g(x)':>8} | {'r*P':>8} | {'2r*g':>8}")
    print("-" * 110)
    
    x = x0.copy()
    r = r0
    history_r = []
    history_x = [x.copy()]
    history_g = []
    
    for k in range(10):
        def Phi(xx): 
            g_val = max(0.0, g(xx))
            return F(xx) + r * g_val**2
        def grad_Phi(xx):
            g_val = max(0.0, g(xx))
            return grad_F(xx) + 2 * r * g_val * grad_g(xx)
            
        x, iters, counters = fletcher_reeves(Phi, grad_Phi, x, eps_inner)
        
        gx = g(x)
        Px = max(0.0, gx)**2
        rP = r * Px
        lam = 2 * r * max(0.0, gx)
        
        history_x.append(x.copy())
        history_g.append(gx)
        history_r.append(r)
        
        print(f"{k:>2} | {r:>8.1f} | ({x[0]:>6.4f}; {x[1]:>6.4f}) | {iters:>4} | {counters['NF']:>4} | {F(x):>8.4f} | {gx:>8.4f} | {rP:>8.4f} | {lam:>8.4f}")
        
        if rP <= eps_inner: break
        r *= c

    x_hat = x - g(x) * grad_g(x) / (grad_g(x) @ grad_g(x))
    print(f"\nВідповідь x* ≈ ({x[0]:.4f}, {x[1]:.4f}), порушення {g(x):.4f}")
    print(f"Після проєкції на межу: ({x_hat[0]:.4f}, {x_hat[1]:.4f}), g = {g(x_hat):.4f}, F = {F(x_hat):.4f}")
    print(f"Аналітично точно: (1.0000, 0.5000), F = 3.7500, lambda = 5")

    print("\n" + "="*110)
    print("ПЕРЕВІРКА: Система 2x2 для x* на межі g(x)=0")
    print("="*110)
    print("Розв'язок: x1 = 1.0, x2 = 0.5, lambda = 5.0")
    print(f"Перевірка: x* = ({x_hat[0]:.4f}, {x_hat[1]:.4f}), lambda = {2*r*max(0.0, g(x)):.4f} (при r→∞)")

    print("\n" + "="*110)
    print("ПРОГІН 2: r = 10^6")
    print("="*110)
    r_fixed = 1e6
    x_test = x0.copy()
    
    def Phi_fixed(xx): 
        g_val = max(0.0, g(xx))
        return F(xx) + r_fixed * g_val**2
    def grad_Phi_fixed(xx):
        g_val = max(0.0, g(xx))
        return grad_F(xx) + 2 * r_fixed * g_val * grad_g(xx)
        
    x_fixed, iters_fixed, counters_fixed = fletcher_reeves(Phi_fixed, grad_Phi_fixed, x_test, eps_inner)
    
    x_fixed_hat = x_fixed - g(x_fixed) * grad_g(x_fixed) / (grad_g(x_fixed) @ grad_g(x_fixed))
    
    print(f"x* при r=10^6 (до проєкції): ({x_fixed[0]:.6f}, {x_fixed[1]:.6f})")
    print(f"x* при r=10^6 (після проєкції): ({x_fixed_hat[0]:.6f}, {x_fixed_hat[1]:.6f})")
    print(f"F(x*) = {F(x_fixed_hat):.6f}, g(x*) = {g(x_fixed_hat):.6e}")
    print(f"lambda = {2*r_fixed*max(0.0, g(x_fixed)):.6f}")
    print(f"Внутрішніх ітерацій: {iters_fixed}, NΦ = {counters_fixed['NF']}")

    x1_vals = np.linspace(-3, 6, 100)
    x2_vals = np.linspace(-4, 4, 100)
    X1, X2 = np.meshgrid(x1_vals, x2_vals)
    Z = 2*X1**2 + X2**2 - 2*X1*X2 + 2*X1 + X2
        
    plt.figure(figsize=(10, 6))
    plt.contour(X1, X2, Z, levels=30, cmap="viridis", alpha=0.5)
    plt.axvline(x=1, color='g', lw=2, label="Межа g(x)=0 (x1=1)")
    plt.axvspan(1, 6, color='green', alpha=0.1, label="Допустима область Ω")
    hist = np.array(history_x)
    plt.plot(hist[:, 0], hist[:, 1], "ro-", label="Траєкторія x(r)")
    plt.plot(x0[0], x0[1], "k*", ms=12, label="Старт (5, 2)")
    plt.plot(-1.5, -2.0, "bx", ms=10, label="Безумовний мінімум")
    plt.plot(1.0, 0.5, "rX", ms=10, label="Умовний мінімум (1, 0.5)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("Зовнішній штраф: Траєкторія x(r)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("lab 11/trajectory.png", dpi=150, bbox_inches="tight")
    plt.close()
    
    plt.figure(figsize=(8, 5))
    plt.semilogx(history_r, history_g, "bo-")
    plt.xlabel("r (логарифмічна шкала)")
    plt.ylabel("Порушення g(x(r))")
    plt.title("Зменшення порушення зі зростанням r")
    plt.grid(alpha=0.3)
    plt.savefig("lab 11/g_vs_r.png", dpi=150, bbox_inches="tight")
    plt.close()