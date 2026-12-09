import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fractions import Fraction
import os
import itertools

def fmt(val):
    if isinstance(val, Fraction):
        return str(val) if val.denominator != 1 else str(val.numerator)
    return str(val)

def print_tableau(T, basis, n_vars, total_vars, title=""):
    if title: print(f"\n--- {title} ---")
    headers = [f"x{i+1}" for i in range(n_vars)] + [f"s{i+1}" for i in range(total_vars - n_vars - 1)] + ["b"]
    if total_vars > len(headers):
        headers = [f"x{i+1}" for i in range(n_vars)] + [f"s{i+1}" for i in range(total_vars - n_vars - 2)] + ["w1", "b"]
    
    print(f"{'Базис':<6} | " + " | ".join(f"{h:^5}" for h in headers))
    print("-" * (9 + 8 * len(headers)))
    for i, row in enumerate(T):
        name = "Z" if i == len(T)-1 else basis[i]
        if name == "W": name = "W"
        row_str = " | ".join(f"{fmt(val):^5}" for val in row)
        print(f"{name:<6} | {row_str}")

def simplex_part1():
    print("="*70)
    print("ЧАСТИНА 1: Z = 6x1 + 7x2 -> max")
    print("Обмеження: x1 <= 3, x2 <= 4, 3x1 + 3x2 <= 18")
    print("="*70)
    
    c = [Fraction(6), Fraction(7)]
    A = [
        [Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(1)],
        [Fraction(3), Fraction(3)]
    ]
    b = [Fraction(3), Fraction(4), Fraction(18)]
    n, m = 2, 3
    
    def run_simplex(rule):
        T = []
        for i in range(m):
            row = A[i] + [Fraction(1) if i == j else Fraction(0) for j in range(m)] + [b[i]]
            T.append(row)
        T.append([-x for x in c] + [Fraction(0)] * m + [Fraction(0)])
        
        basis = [f"s{i+1}" for i in range(m)]
        step = 0
        print_tableau(T, basis, n, n+m+1, f"Початкова таблиця (Правило: {rule})")
        
        path = [] # Для графіка
        
        while True:
            z_row = T[-1][:-1]
            neg_indices = [j for j, val in enumerate(z_row) if val < 0]
            if not neg_indices:
                print("\n-> ОПТИМУМ.")
                break
                
            if rule == "dantzig":
                col = min(neg_indices, key=lambda j: z_row[j])
            else:
                col = neg_indices[0]
                
            col_vals = [T[i][col] for i in range(m)]
            if all(val <= 0 for val in col_vals):
                print("\n-> Z НЕОБМЕЖЕНА.")
                return None, None, None, path
                
            ratios = [(T[i][-1] / T[i][col], i) for i in range(m) if T[i][col] > 0]
            row = min(ratios, key=lambda x: x[0])[1]
            
            cur_x = [Fraction(0)]*n
            for i, b_name in enumerate(basis):
                if b_name.startswith("x"):
                    idx = int(b_name[1:]) - 1
                    if idx < n: cur_x[idx] = T[i][-1]
            path.append((float(cur_x[0]), float(cur_x[1])))
            
            print(f"Крок {step+1}: Вводимо {'x' if col < n else 's'}{col+1 if col < n else col-n+1}, виводимо {basis[row]} (відношення {ratios})")
            
            pivot = T[row][col]
            T[row] = [val / pivot for val in T[row]]
            for i in range(m + 1):
                if i != row and T[i][col] != 0:
                    factor = T[i][col]
                    T[i] = [T[i][j] - factor * T[row][j] for j in range(len(T[i]))]
                    
            if col < n:
                basis[row] = f"x{col+1}"
            else:
                basis[row] = f"s{col-n+1}"
                
            step += 1
            print_tableau(T, basis, n, n+m+1, f"Таблиця {step}")
            
        x = [Fraction(0)] * n
        for i, b_name in enumerate(basis):
            if b_name.startswith("x"):
                idx = int(b_name[1:]) - 1
                if idx < n: x[idx] = T[i][-1]
        path.append((float(x[0]), float(x[1])))
        
        Z = T[-1][-1]
        shadows = T[-1][n:n+m]
        return x, Z, shadows, path

    x_d, Z_d, sh_d, path_d = run_simplex("dantzig")
    if x_d: print(f"\nРезультат (Данциг): x* = ({fmt(x_d[0])}; {fmt(x_d[1])}), Z* = {fmt(Z_d)}")
    if sh_d: print(f"Тіньові ціни (y) = ({fmt(sh_d[0])}; {fmt(sh_d[1])}; {fmt(sh_d[2])})")
    
    print("\n" + "-"*70)
    x_b, Z_b, sh_b, path_b = run_simplex("bland")
    if x_b: print(f"\nРезультат (Бленд): x* = ({fmt(x_b[0])}; {fmt(x_b[1])}), Z* = {fmt(Z_b)}")

    return path_d, path_b, x_d, Z_d

def simplex_part2():
    print("\n" + "="*70)
    print("ЧАСТИНА 2: W = 9x1 + 2x2 -> min")
    print("Обмеження: 2x1 + x2 >= 12, x1 <= 8, x2 <= 6")
    print("="*70)
    
    print("Фаза 1: Мінімізація штучної змінної w1")
    T1 = [
        [Fraction(2), Fraction(1), Fraction(-1), Fraction(0), Fraction(0), Fraction(1), Fraction(12)], # w1
        [Fraction(1), Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(8)],  # s2
        [Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(6)]   # s3
    ]
    W1_row = [Fraction(-2), Fraction(-1), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(-12)]
    T1.append(W1_row)
    
    basis1 = ["w1", "s2", "s3"]
    n_vars, m_eqs = 2, 3
    total_vars = 6
    
    print_tableau(T1, basis1, n_vars, total_vars, "Початкова таблиця Фази 1")
    
    while True:
        z_row = T1[-1][:-1]
        neg_indices = [j for j, val in enumerate(z_row) if val < 0]
        if not neg_indices: break
            
        col = min(neg_indices, key=lambda j: z_row[j])
        col_vals = [T1[i][col] for i in range(m_eqs)]
        ratios = [(T1[i][-1] / T1[i][col], i) for i in range(m_eqs) if T1[i][col] > 0]
        row = min(ratios, key=lambda x: x[0])[1]
        
        pivot = T1[row][col]
        T1[row] = [val / pivot for val in T1[row]]
        for i in range(m_eqs + 1):
            if i != row and T1[i][col] != 0:
                factor = T1[i][col]
                T1[i] = [T1[i][j] - factor * T1[row][j] for j in range(len(T1[i]))]
                
        if col < 2: basis1[row] = f"x{col+1}"
        elif col < 5: basis1[row] = f"s{col-1}"
        else: basis1[row] = "w1"
        
        print_tableau(T1, basis1, n_vars, total_vars, "Наступна таблиця Фази 1")

    print("\n" + "-"*70)
    print("Фаза 2: Оптимізація W (max -W)")
    
    T2 = []
    for i in range(m_eqs):
        row = T1[i][:5] + [T1[i][6]] 
        T2.append(row)
        
    Z_row = [Fraction(9), Fraction(2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)]
    T2.append(Z_row)
    basis2 = list(basis1)
    
    for i, var in enumerate(basis2):
        if var.startswith("x") or var.startswith("s"):
            if var.startswith("x"):
                idx = int(var[1:]) - 1
            else:
                idx = n_vars + int(var[1:]) - 1
                
            if idx < 5:
                factor = T2[-1][idx]
                T2[-1] = [T2[-1][j] - factor * T2[i][j] for j in range(6)]
                
    print_tableau(T2, basis2, n_vars, 5, "Початкова таблиця Фази 2")
    
    while True:
        z_row = T2[-1][:-1]
        neg_indices = [j for j, val in enumerate(z_row) if val < 0]
        if not neg_indices:
            print("\n-> ОПТИМУМ.")
            break
            
        col = min(neg_indices, key=lambda j: z_row[j])
        col_vals = [T2[i][col] for i in range(m_eqs)]
        if all(val <= 0 for val in col_vals):
            print("\n-> Задача необмежена.")
            return
            
        ratios = [(T2[i][-1] / T2[i][col], i) for i in range(m_eqs) if T2[i][col] > 0]
        row = min(ratios, key=lambda x: x[0])[1]
        
        pivot = T2[row][col]
        T2[row] = [val / pivot for val in T2[row]]
        for i in range(m_eqs + 1):
            if i != row and T2[i][col] != 0:
                factor = T2[i][col]
                T2[i] = [T2[i][j] - factor * T2[row][j] for j in range(6)]
                
        if col < 2: basis2[row] = f"x{col+1}"
        else: basis2[row] = f"s{col-1}"
        
        print_tableau(T2, basis2, n_vars, 5, "Наступна таблиця Фази 2")
        
    x = [Fraction(0)] * n_vars
    for i, var in enumerate(basis2):
        if var.startswith("x"):
            idx = int(var[1:]) - 1
            if idx < n_vars: x[idx] = T2[i][-1]
            
    W = -T2[-1][-1]
    print(f"\nРезультат: x* = ({fmt(x[0])}; {fmt(x[1])}), W* = {fmt(W)}")
    
    print(f"Тіньові ціни (y) = ({fmt(T2[-1][0])}; {fmt(T2[-1][1])}; {fmt(T2[-1][2])})")

    print("\nПеревірка перебором вершин:")
    vertices = [(0, 6), (3, 6), (6, 0), (8, 0), (8, 6)] 
    for v in vertices:
        if 2*v[0] + v[1] >= 12 and v[0] <= 8 and v[1] <= 6:
            print(f"  Вершина {v}: W = {9*v[0] + 2*v[1]}")

def plot_part1(path_d, path_b):
    os.makedirs('lab13', exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    
    x1 = np.linspace(0, 5, 400)
    ax.axvline(3, color='r', label='x₁ ≤ 3')
    ax.axhline(4, color='b', label='x₂ ≤ 4')
    ax.plot(x1, 6 - x1, 'g', label='3x₁ + 3x₂ ≤ 18 (x₁+x₂≤6)')
    
    ax.fill_between([0, 3], 0, 3, color='grey', alpha=0.1)
    ax.fill_between([0, 2], 3, 4, color='grey', alpha=0.1)

    vertices = [(0,0), (3,0), (3,3), (2,4), (0,4)]
    vx, vy = zip(*vertices)
    ax.plot(vx, vy, 'ko', ms=6, label='Вершини')
    
    if path_d:
        px, py = zip(*path_d)
        ax.plot(px, py, 'r-o', label='Данциг', lw=2)
    if path_b:
        px, py = zip(*path_b)
        ax.plot(px, py, 'b--s', label='Бленд', lw=2, alpha=0.7)

    for z_val in [0, 10, 20, 39]:
        ax.plot(x1, (z_val - 6*x1)/7, '--', alpha=0.5)
        ax.text(3.2, (z_val - 6*3)/7, f'Z={z_val}', fontsize=8)

    ax.set_xlim(-0.5, 5)
    ax.set_ylim(-0.5, 5)
    ax.set_xlabel('x₁')
    ax.set_ylabel('x₂')
    ax.set_title('Частина 1: Z = 6x₁ + 7x₂ → max')
    ax.legend()
    ax.grid(True, linestyle=':')
    plt.savefig('lab13/part1_plot.png', dpi=150)

if __name__ == "__main__":
    path_d, path_b, x_d, Z_d = simplex_part1()
    simplex_part2()
    plot_part1(path_d, path_b)