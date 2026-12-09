import math

def f(x):
    return math.exp(x - 1.0) - 1.0 - x - (x**2) / 2.0 - (x**3) / 6.0

class MethodResult:
    def __init__(self, name, iterations, Nf, x_star, f_star, length, eta):
        self.name = name
        self.iterations = iterations
        self.Nf = Nf
        self.x_star = x_star
        self.f_star = f_star
        self.length = length
        self.eta = eta

def golden_section(a, b, eps):
    tau = (math.sqrt(5.0) - 1.0) / 2.0

    x1 = a + (1.0 - tau) * (b - a)
    x2 = a + tau * (b - a)
    f1 = f(x1)
    f2 = f(x2)
    Nf = 2
    k = 0

    print(f"{'k':<4} {'a_k':<11} {'b_k':<11} {'x1':<11} {'x2':<11} {'f(x1)':<11} {'f(x2)':<11} {'L_k':<11} {'Decision':<24}")
    print("-" * 105)

    while True:
        Lk = b - a
        stop = (Lk <= eps)

        decision = ""
        if stop:
            decision = "STOP"
        elif f1 <= f2:
            decision = "f1 <= f2 -> b = x2"
        else:
            decision = "f1 >  f2 -> a = x1"

        print(f"{k:<4} {a:<11.6f} {b:<11.6f} {x1:<11.6f} {x2:<11.6f} {f1:<11.6f} {f2:<11.6f} {Lk:<11.6f} {decision:<24}")

        if stop:
            break
            
        if f1 <= f2:
            b = x2
            x2 = x1
            f2 = f1
            x1 = a + (1.0 - tau) * (b - a)
            f1 = f(x1)
            Nf += 1
        else:
            a = x1
            x1 = x2
            f1 = f2
            x2 = a + tau * (b - a)
            f2 = f(x2)
            Nf += 1
        k += 1

    x_star = (a + b) / 2.0

    print(f"    x*       = {x_star:.6f}")
    print(f"    f(x*)    = {f(x_star):.6f}")
    print(f"    k        = {k}")
    print(f"    Nf       = {Nf}  (check: ~ k + 1)")
    print(f"    [a, b]   = [{a:.6f}, {b:.6f}]")
    print(f"    Lk       = {b - a:.6f}")

    return MethodResult("Golden Section", k, Nf, x_star, f(x_star), b - a, 1.0 / Nf)

if __name__ == "__main__":
    a0 = 2.70
    b0 = 3.70
    eps = 0.001

    r_gold = golden_section(a0, b0, eps)

    results = [
        MethodResult("Dichotomy",      11, 22, 3.258344, f(3.258344), 0.000588, 1.0/22),
        MethodResult("Half Division",  10, 30, 3.258105, f(3.258105), 0.001953, 1.0/30),
        r_gold
    ]

    print("\n")
    print(f"| {'Method':<20} | {'k':<6} | {'Nf':<6} | {'x*':<12} | {'f(x*)':<12} | {'Lk':<12} | {'eta = 1/Nf':<12} |")
    print(f"|{'-'*22}|{'-'*8}|{'-'*8}|{'-'*14}|{'-'*14}|{'-'*14}|{'-'*14}|")

    for r in results:
        print(f"| {r.name:<20} | {r.iterations:<6} | {r.Nf:<6} | {r.x_star:<12.6f} | {r.f_star:<12.6f} | {r.length:<12.6f} | {r.eta:<12.6f} |")