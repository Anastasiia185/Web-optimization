import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

def F(x):
    return 2*x[0]**2 + x[1]**2 - 2*x[0]*x[1] + 2*x[0] + x[1]

def grad_F(x):
    return np.array([4*x[0] - 2*x[1] + 2, -2*x[0] + 2*x[1] + 1])

def g1(x): return 1.0 - x[0]
def grad_g1(x): return np.array([-1.0, 0.0])

def g2(x): return x[1]
def grad_g2(x): return np.array([0.0, 1.0])

def safe_descent(F_func, grad_func, x0, eps=0.01, h_init=1.0):
    x = np.array(x0, float)
    h = h_init
    k = 0
    while np.linalg.norm(grad_func(x)) > eps and k < 1000:
        g_val = grad_func(x)
        d = -g_val / np.linalg.norm(g_val)
        
        while True:
            x_new = x + h * d
            F_new = F_func(x_new)
            if not (np.isnan(F_new) or np.isinf(F_new)) and F_new < F_func(x):
                break
            h /= 2.0
            if h < 1e-10:
                return x, k
        x = x_new
        k += 1
        h = min(h * 1.2, 1.0) 
    return x, k

if __name__ == "__main__":
    os.makedirs("lab 11", exist_ok=True)
    
    summary_table = []

    print("="*105)
    print("ТЕСТ 1: Бар'єр для двох обмежень (x1 >= 1, x2 <= 0)")
    print("="*105)
    print(f"{'k':>2} | {'mu':>8} | {'x1':>8} | {'x2':>8} | {'F(x)':>8} | {'g1(x)':>8} | {'g2(x)':>8} | {'lam1':>8} | {'lam2':>8}")
    print("-" * 105)
    
    x = np.array([5.0, -2.0]) 
    mu = 10.0
    eps = 0.01
    
    for k in range(10):
        def Phi(xx):
            g1v, g2v = g1(xx), g2(xx)
            if g1v >= 0 or g2v >= 0: return 1e10 # Бар'єр
            return F(xx) - mu * (np.log(-g1v) + np.log(-g2v))
            
        def grad_Phi(xx):
            g1v, g2v = g1(xx), g2(xx)
            return grad_F(xx) - mu / g1v * grad_g1(xx) - mu / g2v * grad_g2(xx)
            
        x, iters = safe_descent(Phi, grad_Phi, x, eps)
        
        g1x, g2x = g1(x), g2(x)
        lam1 = -mu / g1x if g1x < 0 else 0
        lam2 = -mu / g2x if g2x < 0 else 0
        
        print(f"{k:>2} | {mu:>8.4f} | {x[0]:>8.4f} | {x[1]:>8.4f} | {F(x):>8.4f} | {g1x:>8.4f} | {g2x:>8.4f} | {lam1:>8.4f} | {lam2:>8.4f}")
        
        if mu * 2 <= eps: break
        mu /= 10.0

    print(f"-> Аналітично точно: x* = (1.0; 0.0), F* = 4.0, lambda = (6.0; 1.0)")
    summary_table.append(("2 обмеження (кут)", "x* = (1.0, 0.0)", f"F* = {F(x):.4f}", f"λ = ({lam1:.2f}, {lam2:.2f})"))

    print("\n" + "="*105)
    print("ТЕСТ 2: Бар'єр для одного обмеження (x1 >= 1, x2 вільний)")
    print("="*105)
    print(f"{'k':>2} | {'mu':>8} | {'x1':>8} | {'x2':>8} | {'F(x)':>8} | {'g1(x)':>8} | {'lam1':>8}")
    print("-" * 85)
    
    x = np.array([5.0, 2.0])
    mu = 10.0
    for k in range(10):
        def Phi1(xx):
            gv = g1(xx)
            if gv >= 0: return 1e10
            return F(xx) - mu * np.log(-gv)
            
        def grad_Phi1(xx):
            gv = g1(xx)
            return grad_F(xx) - mu / gv * grad_g1(xx)
            
        x, iters = safe_descent(Phi1, grad_Phi1, x, eps)
        
        g1x = g1(x)
        lam1 = -mu / g1x if g1x < 0 else 0
        print(f"{k:>2} | {mu:>8.4f} | {x[0]:>8.4f} | {x[1]:>8.4f} | {F(x):>8.4f} | {g1x:>8.4f} | {lam1:>8.4f}")
        
        if mu * 2 <= eps: break
        mu /= 10.0
    print(f"-> Аналітично точно: x* = (1.0; 0.5), F* = 3.75, lambda = 5.0")
    summary_table.append(("1 обмеження (x1>=1)", f"x* = ({x[0]:.4f}, {x[1]:.4f})", f"F* = {F(x):.4f}", f"λ = {lam1:.2f}"))

    print("\n" + "="*105)
    print("ТЕСТ 3: Двостороннє обмеження на x2 (-2 <= x2 <= 2)")
    print("="*105)
    print(f"{'k':>2} | {'mu':>8} | {'x1':>8} | {'x2':>8} | {'F(x)':>8} | {'x2+2':>8} | {'2-x2':>8}")
    print("-" * 75)
    
    x = np.array([5.0, 0.0]) 
    mu = 10.0
    for k in range(10):
        def Phi2(xx):
            g_low = -2.0 - xx[1]  
            g_high = xx[1] - 2.0  
            if g_low >= 0 or g_high >= 0: return 1e10
            return F(xx) - mu * (np.log(-g_low) + np.log(-g_high))
            
        def grad_Phi2(xx):
            g_low = -2.0 - xx[1]
            g_high = xx[1] - 2.0
            return grad_F(xx) + np.array([0, mu/g_low - mu/g_high])
            
        x, iters = safe_descent(Phi2, grad_Phi2, x, eps)
        print(f"{k:>2} | {mu:>8.4f} | {x[0]:>8.4f} | {x[1]:>8.4f} | {F(x):>8.4f} | {-2-x[1]:>8.4f} | {x[1]-2:>8.4f}")
        if mu * 2 <= eps: break
        mu /= 10.0
    summary_table.append(("Двостороннє (x2 в [-2,2])", f"x* = ({x[0]:.4f}, {x[1]:.4f})", f"F* = {F(x):.4f}", "-"))

    print("\n" + "="*105)
    print("ТЕСТ 4: Обмеження-рівність (x1 + x2 = 3)")
    print("="*105)
    def h_eq(x): return x[0] + x[1] - 3.0
    def grad_h_eq(x): return np.array([1.0, 1.0])
    
    x = np.array([5.0, 2.0])
    mu = 10.0
    print(f"{'k':>2} | {'mu':>8} | {'x1':>8} | {'x2':>8} | {'F(x)':>8} | {'h(x)':>8}")
    print("-" * 80)
    for k in range(10):
        def Phi_h(xx):
            hv = h_eq(xx)
            return F(xx) + mu * hv**2  
        def grad_Phi_h(xx):
            hv = h_eq(xx)
            return grad_F(xx) + 2 * mu * hv * grad_h_eq(xx)
            
        x, iters = safe_descent(Phi_h, grad_Phi_h, x, eps)
        hx = h_eq(x)
        print(f"{k:>2} | {mu:>8.4f} | {x[0]:>8.4f} | {x[1]:>8.4f} | {F(x):>8.4f} | {hx:>8.4f}")
        if abs(hx) <= eps: break
        mu *= 10
    summary_table.append(("Рівність (x1+x2=3)", f"x* = ({x[0]:.4f}, {x[1]:.4f})", f"F* = {F(x):.4f}", "-"))

    print("\n" + "="*105)
    print("ТЕСТ 5: Дослідження впливу параметра c та eps (на 2-му обмеженні)")
    print("="*105)
    print(f"{'c':>6} | {'eps':>6} | {'k_outer':>8} | {'x1':>8} | {'x2':>8} | {'F(x)':>8}")
    print("-" * 65)
    for c_test in [2.0, 10.0, 100.0]:
        for eps_test in [0.1, 0.01, 0.001]:
            x_t = np.array([5.0, -2.0])
            mu_t = 10.0
            k_outer = 0
            for k in range(15):
                def Phi_t(xx):
                    g1v, g2v = g1(xx), g2(xx)
                    if g1v >= 0 or g2v >= 0: return 1e10
                    return F(xx) - mu_t * (np.log(-g1v) + np.log(-g2v))
                def grad_Phi_t(xx):
                    g1v, g2v = g1(xx), g2(xx)
                    return grad_F(xx) - mu_t / g1v * grad_g1(xx) - mu_t / g2v * grad_g2(xx)
                
                x_t, _ = safe_descent(Phi_t, grad_Phi_t, x_t, eps_test)
                k_outer += 1
                if mu_t * 2 <= eps_test: break
                mu_t /= c_test
            print(f"{c_test:>6.1f} | {eps_test:>6.3f} | {k_outer:>8} | {x_t[0]:>8.4f} | {x_t[1]:>8.4f} | {F(x_t):>8.4f}")

    print("\n" + "="*105)
    print("ТЕСТ 6: Коло (невипукла область, g(x) = 16 - x1^2 - x2^2 >= 0)")
    print("="*105)
    def g_circle(x): return 16.0 - x[0]**2 - x[1]**2
    def grad_g_circle(x): return np.array([-2.0*x[0], -2.0*x[1]])
    
    starts = [np.array([5.0, 1.0]), np.array([-5.0, -1.0])] 
    
    for idx, x_start in enumerate(starts):
        print(f"\nСтарт {idx+1}: ({x_start[0]:.1f}, {x_start[1]:.1f})")
        print(f"{'k':>2} | {'mu':>8} | {'x1':>8} | {'x2':>8} | {'F(x)':>8} | {'g(x)':>8} | {'||x||':>8} | {'lam':>8}")
        print("-" * 75)
        
        x = x_start.copy()
        mu = 10.0
        for k in range(10):
            def Phi_c(xx):
                gv = g_circle(xx)
                if gv >= 0: return 1e10
                return F(xx) - mu * np.log(-gv)
            def grad_Phi_c(xx):
                gv = g_circle(xx)
                return grad_F(xx) - mu / gv * grad_g_circle(xx)
                
            x, _ = safe_descent(Phi_c, grad_Phi_c, x, eps)
            gx = g_circle(x)
            norm_x = np.linalg.norm(x)
            lam = -mu / gx if gx < 0 else 0
            print(f"{k:>2} | {mu:>8.4f} | {x[0]:>8.4f} | {x[1]:>8.4f} | {F(x):>8.4f} | {gx:>8.4f} | {norm_x:>8.4f} | {lam:>8.4f}")
            if mu * 1 <= eps: break
            mu /= 10.0
        summary_table.append((f"Коло (Старт {idx+1})", f"x* = ({x[0]:.4f}, {x[1]:.4f})", f"F* = {F(x):.4f}", f"||x|| = {norm_x:.2f}"))

    print("\n" + "="*105)
    print("ЗВЕДЕНА ТАБЛИЦЯ РЕЗУЛЬТАТІВ")
    print("="*105)
    print(f"| {'Задача':<30} | {'Оптимум x*':<25} | {'F(x*)':<12} | {'Множники / Примітка':<20} |")
    print("-" * 105)
    for task, x_str, f_str, extra in summary_table:
        print(f"| {task:<30} | {x_str:<25} | {f_str:<12} | {extra:<20} |")
    print("="*105)