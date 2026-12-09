import math

def f(x):
    return math.exp(x - 1.0) - 1.0 - x - (x**2) / 2.0 - (x**3) / 6.0

def dichotomy():
    a = 2.70
    b = 3.70
    
    eps = 0.001
    sigma = eps / 10.0

    print(f"{'k':<4} {'x1':<10} {'x2':<10} {'f(x1)':<12} {'f(x2)':<12} {'ak':<10} {'bk':<10} {'Lk':<10}")
    print("-" * 80)

    k = 0
    while (b - a) > eps:
        x1 = (a + b - sigma) / 2.0
        x2 = (a + b + sigma) / 2.0
        
        f1 = f(x1)
        f2 = f(x2)

        if f1 < f2:
            b = x2
        else:
            a = x1

        Lk = b - a

        print(f"{k:<4} {x1:<10.4f} {x2:<10.4f} {f1:<12.4f} {f2:<12.4f} {a:<10.4f} {b:<10.4f} {Lk:<10.6f}")

        k += 1

    x_star = (a + b) / 2.0
    
    print("\nResult:")
    print(f"x* = {x_star:.6f}")
    print(f"f(x*) = {f(x_star):.6f}")
    print(f"Iterations: {k}")
    print(f"Interval: [{a:.4f}, {b:.4f}]")

if __name__ == "__main__":
    dichotomy()