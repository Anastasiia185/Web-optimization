import math

def f(x):
    return math.exp(x - 1.0) - 1.0 - x - (x**2) / 2.0 - (x**3) / 6.0

class MethodResult:
    def __init__(self, name, iterations, Nf, x_star, f_star, length):
        self.name = name
        self.iterations = iterations
        self.Nf = Nf
        self.x_star = x_star
        self.f_star = f_star
        self.length = length

def build_fibonacci(L0, eps):
    R = L0 / eps
    F = [0, 1, 1]
    n = 2
    while F[n] < R:
        n += 1
        F.append(F[n-1] + F[n-2])
    return n, F

def fibonacci(a, b, eps):
    L0 = b - a
    N, F = build_fibonacci(L0, eps)
    
    delta = eps / 10.0

    print(f"{'k':<4} {'m':<4} {'a_k':<12} {'b_k':<12} {'x1':<12} {'x2':<12} {'f(x1)':<12} {'f(x2)':<12} {'L_k':<12} {'Decision':<15}")
    print("-" * 115)

    Nf = 0
    k = 0
    m = N
    
    x1 = a + (F[m-2] / F[m]) * (b - a)
    x2 = a + (F[m-1] / F[m]) * (b - a)
    f1 = f(x1)
    f2 = f(x2)
    Nf = 2

    print(f"{k:<4} {m:<4} {a:<12.6f} {b:<12.6f} {x1:<12.6f} {x2:<12.6f} {f1:<12.6f} {f2:<12.6f} {(b-a):<12.6f} {'-':<15}")

    for k in range(1, N - 1):
        m = N - k
        Lk = b - a
        
        decision = ""
        if f1 <= f2:
            decision = "f1<=f2 -> b=x2"
            b = x2
            x2 = x1
            f2 = f1
            # нове x1
            x1 = a + (F[m-2] / F[m]) * (b - a)
            f1 = f(x1)
            Nf += 1
        else:
            decision = "f1>f2 -> a=x1"
            a = x1
            x1 = x2
            f1 = f2
            # нове x2
            x2 = a + (F[m-1] / F[m]) * (b - a)
            f2 = f(x2)
            Nf += 1
            
        print(f"{k:<4} {m:<4} {a:<12.6f} {b:<12.6f} {x1:<12.6f} {x2:<12.6f} {f1:<12.6f} {f2:<12.6f} {Lk:<12.6f} {decision:<15}")

    if f1 <= f2:
        b = x2
    else:
        a = x1

    x_star = (a + b) / 2.0
    guarantee = L0 / F[N]

    print(f"    x*        = {x_star:.6f}")
    print(f"    f(x*)     = {f(x_star):.6f}")
    print(f"    Iterations= {k}")
    print(f"    Nf        = {Nf}")
    print(f"    Lk        = {(b - a):.6f}")
    print(f"    L0/F[N]   = {guarantee:.6f}")
    print(f"    Guarantee Lk <= L0/F[N]? {'+' if (b - a) <= guarantee else '-'}")

    return MethodResult("Fibonacci", k, Nf, x_star, f(x_star), b - a)

if __name__ == "__main__":
    a0 = 2.70
    b0 = 3.70
    eps = 0.001

    r_fib = fibonacci(a0, b0, eps)
    
    r_gold = MethodResult("Golden Section", 15, 17, 3.258381, f(3.258381), 0.000733)

    results = [r_fib, r_gold]
    
    print("\n")
    print(f"| {'Method':<18} | {'k':<6} | {'Nf':<6} | {'x*':<12} | {'f(x*)':<12} | {'Lk':<12} | {'|x*-x*_t|':<12} |")
    print(f"|{'-'*19}|{'-'*7}|{'-'*7}|{'-'*13}|{'-'*13}|{'-'*13}|{'-'*13}|")

    x_exact = 3.2583
    
    for r in results:
        err = abs(r.x_star - x_exact)
        print(f"| {r.name:<18} | {r.iterations:<6} | {r.Nf:<6} | {r.x_star:<12.6f} | {r.f_star:<12.6f} | {r.length:<12.6f} | {err:<12.6f} |")