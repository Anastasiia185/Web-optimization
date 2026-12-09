import math

def f(x):
    return math.exp(x - 1.0) - 1.0 - x - (x**2) / 2.0 - (x**3) / 6.0

def divide_half():
    a = 2.70
    b = 3.70
    
    eps = 0.001
    sigma = eps / 10.0

    print(f"{'k':<4} {'x1':<10} {'xm':<10} {'x2':<10} {'f(x1)':<12} {'f(xm)':<12} {'f(x2)':<12} {'Lk':<10}")
    print("-" * 82)

    k = 0
    while (b - a) > eps:
        xm = (a + b) / 2.0      
        x1 = xm - sigma
        x2 = xm + sigma
        
        if x1 < a: x1 = a
        if x2 > b: x2 = b
        
        f1 = f(x1)
        fm = f(xm)
        f2 = f(x2)
        Lk = b - a   

        print(f"{k:<4} {x1:<10.4f} {xm:<10.4f} {x2:<10.4f} {f1:<12.4f} {fm:<12.4f} {f2:<12.4f} {Lk:<10.6f}")

        if fm < f1 and fm < f2:
            if f1 < f2:
                b = xm
            else:
                a = xm
        elif f1 < fm:
            b = xm
        else:
            a = xm

        k += 1

    x_star = (a + b) / 2.0
    print("\nResult:")
    print(f"x* = {x_star:.6f}")
    print(f"f(x*) = {f(x_star):.6f}")
    print(f"Iterations: {k}")
    print(f"Interval: [{a:.4f}, {b:.4f}]")

if __name__ == "__main__":
    divide_half()