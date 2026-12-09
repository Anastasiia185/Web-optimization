import math

def f(x):
    return math.exp(x - 1.0) - 1.0 - x - (x**2) / 2.0 - (x**3) / 6.0

def df(x):
    return math.exp(x - 1.0) - 1.0 - x - (x**2) / 2.0

def d2f(x):
    return math.exp(x - 1.0) - 1.0 - x

class MethodResult:
    def __init__(self, name, iterations, Nf, Ndf, Nd2f, x_star, f_star, error):
        self.name = name
        self.iterations = iterations
        self.Nf = Nf
        self.Ndf = Ndf
        self.Nd2f = Nd2f
        self.x_star = x_star
        self.f_star = f_star
        self.error = error

def newton_classic(x0, eps):
    print("\nPART A: Класичний метод Ньютона")
    print(f"x0 = {x0}, eps = {eps}\n")

    print(f"{'k':<4} {'x_k':<12} {'f(x_k)':<14} {'f\'(x_k)':<14} {'|f\'(x_k)|':<14} {'f\'\'(x_k)':<14}")
    print("-" * 72)

    x = x0
    Nf = 0
    Ndf = 0
    Nd2f = 0
    k = 0

    val_f = f(x)
    val_df = df(x)
    val_d2f = d2f(x)
    Nf += 1; Ndf += 1; Nd2f += 1

    print(f"{k:<4} {x:<12.6f} {val_f:<14.6f} {val_df:<14.6f} {abs(val_df):<14.6f} {val_d2f:<14.6f}")

    while abs(df(x)) > eps:
        d1 = df(x)
        d2 = d2f(x)
        Ndf += 1; Nd2f += 1

        if d2 < 1e-12:
            print("d2 <= 0 -- stop (would go to maximum)")
            break

        x = x - d1 / d2
        k += 1

        val_f = f(x)
        val_df = df(x)
        val_d2f = d2f(x)
        Nf += 1; Ndf += 1; Nd2f += 1

        print(f"{k:<4} {x:<12.6f} {val_f:<14.6f} {val_df:<14.6f} {abs(val_df):<14.6f} {val_d2f:<14.6f}")

    x_star = x
    f_star = f(x)
    Nf += 1
    
    x_exact = 3.258344 
    err = abs(x_star - x_exact)
    
    print(f"    x* = {x_star:.6f}")
    print(f"    f(x*)= {f_star:.6f}")
    print(f"    Iterations= {k}")
    print(f"    Nf = {Nf}, Ndf = {Ndf}, Nd2f = {Nd2f}")
    print(f"    |x*-x*_t| = {err:.6f}\n")

    return MethodResult("Newton (classic)", k, Nf, Ndf, Nd2f, x_star, f_star, err)

def newton_raphson(x0, eps, alpha):
    print("\nPART B: Метод Ньютона-Рафсона (з дробленням кроку)")
    print(f"x0 = {x0}, eps = {eps}, alpha = {alpha}\n")

    print(f"{'k':<4} {'x_k':<12} {'f(x_k)':<12} {'f\'(x_k)':<12} {'f\'\'(x_k)':<12} {'t':<8} {'x_bar':<12} {'f(x_bar)':<12} {'f\'(x_bar)':<12} {'Перевірка':<12}")
    print("-" * 108)

    x = x0
    Nf = 0
    Ndf = 0
    Nd2f = 0
    k = 0

    val_f = f(x)
    val_df = df(x)
    val_d2f = d2f(x)
    Nf += 1; Ndf += 1; Nd2f += 1

    print(f"{k:<4} {x:<12.6f} {val_f:<12.6f} {val_df:<12.6f} {val_d2f:<12.6f} {'-':<8} {'-':<12} {'-':<12} {'-':<12} {'-':<12}")

    done = False
    while not done and k < 50:
        d1 = df(x)
        d2 = d2f(x)
        Ndf += 1; Nd2f += 1

        if abs(d1) <= eps:
            print("|f'| <= eps -- STOP")
            break
        if d2 <= 1e-12:
            print("d2 <= 0 -- stop")
            break

        t = 1.0
        accepted = False
        x_bar = x
        f_bar = f(x)
        d1_bar = d1

        while True:
            x_bar = x - t * d1 / d2
            d1_bar = df(x_bar)
            f_bar = f(x_bar)
            Nf += 1; Ndf += 1

            rhs = f(x) - alpha * t * d1 * d1 / d2
            Nf += 1 
            
            is_ok = f_bar <= rhs
            status = "OK" if is_ok else "reject"

            print(f"{k+1:<4} {x:<12.6f} {f(x):<12.6f} {d1:<12.6f} {d2:<12.6f} {t:<8.4f} {x_bar:<12.6f} {f_bar:<12.6f} {d1_bar:<12.6f} {status:<12}")

            if abs(d1_bar) <= eps:
                x = x_bar
                d1 = d1_bar
                accepted = True
                done = True
                break

            if is_ok:
                x = x_bar
                accepted = True
                break

            t /= 2.0
            if t < 1e-8:
                print("t too small -- stop")
                done = True
                break

        if not accepted and not done:
            break
        k += 1

    x_star = x
    f_star = f(x)
    Nf += 1
    
    x_exact = 3.258344
    err = abs(x_star - x_exact)
    
    print(f"    x* = {x_star:.6f}")
    print(f"    f(x*)= {f_star:.6f}")
    print(f"    Iterations= {k}")
    print(f"    Nf = {Nf}, Ndf = {Ndf}, Nd2f = {Nd2f}")
    print(f"    |x*-x*_t| = {err:.6f}\n")

    return MethodResult("Newton-Raphson", k, Nf, Ndf, Nd2f, x_star, f_star, err)

if __name__ == "__main__":
    x0 = 2.70
    eps = 0.001
    alpha = 0.5

    print("f(x)  = e^(x-1) - 1 - x - x^2/2 - x^3/6")
    print("f'(x) = e^(x-1) - 1 - x - x^2/2")
    print("f''(x)= e^(x-1) - 1 - x")
    print("Інтервал з методу Свенна: [2.70, 3.70]")
    print(f"x0 = {x0}, eps = {eps}")

    r_newton = newton_classic(x0, eps)
    r_nr = newton_raphson(x0, eps, alpha)

    x_exact_val = 3.258344
    r_dich = MethodResult("Dichotomy",      11, 22, 0, 0, 3.258344, -5.765048, abs(3.258344 - x_exact_val))
    r_half = MethodResult("Half Division",  10, 30, 0, 0, 3.258105, -5.765048, abs(3.258105 - x_exact_val))
    r_gold = MethodResult("Golden Section", 15, 17, 0, 0, 3.258381, -5.765048, abs(3.258381 - x_exact_val))
    r_fib  = MethodResult("Fibonacci",      15, 17, 0, 0, 3.258234, -5.765048, abs(3.258234 - x_exact_val))
    r_pow  = MethodResult("Powell",          6,  9, 0, 0, 3.258067, -5.765048, abs(3.258067 - x_exact_val))

    results = [r_newton, r_nr, r_dich, r_half, r_gold, r_fib, r_pow]

    print(f"| {'Method':<20} | {'k':<4} | {'Nf':<4} | {'Ndf':<4} | {'Nd2f':<4} | {'x*':<12} | {'f(x*)':<12} | {'|x*-x*_t|':<12} |")
    print(f"|{'-'*22}|{'-'*6}|{'-'*6}|{'-'*6}|{'-'*6}|{'-'*14}|{'-'*14}|{'-'*14}|")

    for r in results:
        print(f"| {r.name:<20} | {r.iterations:<4} | {r.Nf:<4} | {r.Ndf:<4} | {r.Nd2f:<4} | {r.x_star:<12.6f} | {r.f_star:<12.6f} | {r.error:<12.6f} |")