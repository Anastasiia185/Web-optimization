import math

def f(x):
    return math.exp(x - 1.0) - 1.0 - x - (x**2) / 2.0 - (x**3) / 6.0

class MethodResult:
    def __init__(self, name, iterations, Nf, x_star, f_star, error):
        self.name = name
        self.iterations = iterations
        self.Nf = Nf
        self.x_star = x_star
        self.f_star = f_star
        self.error = error

def powell(x1, x2, x3, sf, sx):
    f1 = f(x1)
    f2 = f(x2)
    f3 = f(x3)
    Nf = 3 

    print(f"{'k':<4} {'x1':<11} {'x2':<11} {'x3':<11} {'f(x1)':<11} {'f(x2)':<11} {'f(x3)':<11} {'a1':<11} {'a2':<11} {'x_bar':<11} {'f(x_bar)':<11} {'|fmin-f|':<11} {'|xmin-x|':<11} {'Decision':<12}")
    print("-" * 155)

    x_bar = x2
    f_bar = f2
    k_final = 0

    for k in range(1, 52):
        k_final = k
        xs = [x1, x2, x3]
        fs = [f1, f2, f3]
        
        i_min = 0
        i_max = 0
        for i in range(1, 3):
            if fs[i] < fs[i_min]: i_min = i
            if fs[i] > fs[i_max]: i_max = i
        if abs(x2 - x1) < 1e-12 or abs(x3 - x2) < 1e-12:
            print("Division by zero — stop. Change dx.")
            break

        a1 = (f2 - f1) / (x2 - x1)
        a2 = ((f3 - f1) / (x3 - x1) - a1) / (x3 - x2)
        
        if abs(a2) < 1e-12:
            print("Division by zero (a2) — stop.")
            break

        if a2 > 0:
            x_bar = -a1 / (2.0 * a2) + (x1 + x2) / 2.0
        else:
            x_bar = 2.0 * xs[i_min] - xs[i_max]
            
        f_bar = f(x_bar)
        Nf += 1

        dF = abs(fs[i_min] - f_bar)
        dX = abs(xs[i_min] - x_bar)
        decision = ""
        converged = False

        if dF <= sf and dX <= sx:
            decision = "both < sigma -> STOP"
            converged = True
        else:
            if abs(x_bar - xs[i_min]) > 1e-12:
                if i_max == 0:
                    x1 = x_bar; f1 = f_bar; decision = "x1 <- xbar"
                elif i_max == 1:
                    x2 = x_bar; f2 = f_bar; decision = "x2 <- xbar"
                else:
                    x3 = x_bar; f3 = f_bar; decision = "x3 <- xbar"
            else:
                decision = "xbar==xmin — skip"

        print(f"{k:<4} {x1:<11.6f} {x2:<11.6f} {x3:<11.6f} {f1:<11.6f} {f2:<11.6f} {f3:<11.6f} {a1:<11.6f} {a2:<11.6f} {x_bar:<11.6f} {f_bar:<11.6f} {dF:<11.6f} {dX:<11.6f} {decision:<12}")

        if converged:
            break

    x_star = x_bar
    f_star = f_bar

    print(f"\nResult:\n    x* = {x_star:.6f}\n    f(x*)= {f_star:.6f}\n    Nf= {Nf}")

    x_exact = 3.258344
    err = abs(x_star - x_exact)
    print(f"    |x*-x*_t| = {err:.6f}\n")

    return MethodResult("Powell", k_final, Nf, x_star, f_star, err)

if __name__ == "__main__":
    a0 = 2.70
    b0 = 3.70
    dx = 0.05
    sf = 0.01
    sx = 0.001

    x1 = a0
    x2 = a0 + dx
    x3 = a0 + 2.0 * dx

    print(f"f(x) = e^(x-1) - 1 - x - x^2/2 - x^3/6")
    print(f"Interval: [{a0}, {b0}]")
    
    if f(x1) < f(x2):
        dx = -dx
        print(f"f(x1) < f(x2) -> змінюємо напрямок на зворотний (dx = {dx})")
    
    x2 = x1 + dx
    x3 = x1 + 2.0 * dx
    
    print(f"dx = {dx}  =>  x1 = {x1:.4f}, x2 = {x2:.4f}, x3 = {x3:.4f}\n")

    r_powell = powell(x1, x2, x3, sf, sx)

    x_exact_val = 3.258344
    r_dich = MethodResult("Dichotomy",      11, 22, 3.258344, -5.765048, abs(3.258344 - x_exact_val))
    r_half = MethodResult("Half Division",  10, 30, 3.258105, -5.765048, abs(3.258105 - x_exact_val))
    r_gold = MethodResult("Golden Section", 15, 17, 3.258381, -5.765048, abs(3.258381 - x_exact_val))
    r_fib  = MethodResult("Fibonacci",      15, 17, 3.258234, -5.765048, abs(3.258234 - x_exact_val))

    results = [r_powell, r_dich, r_half, r_gold, r_fib]
    
    print(f"| {'Method':<18} | {'k':<6} | {'Nf':<6} | {'x*':<12} | {'f(x*)':<12} | {'|x*-x*_t|':<12} |")
    print(f"|{'-'*19}|{'-'*7}|{'-'*7}|{'-'*13}|{'-'*13}|{'-'*13}|")

    for r in results:
        print(f"| {r.name:<18} | {r.iterations:<6} | {r.Nf:<6} | {r.x_star:<12.6f} | {r.f_star:<12.6f} | {r.error:<12.6f} |")