import math

def f(x):
    return math.exp(x - 1.0) - 1.0 - x - (x**2)/2.0 - (x**3)/6.0

def swann():
    x0 = 3.20
    delta = 0.5
    
    print(f"{'k':<6} {'Delta':<12} {'xk':<12} {'f(xk)':<14} {'f(xk)<f(xk-1)?':<18} {'[a0, b0]':<24}")
    print("-" * 88)

    f0 = f(x0)
    
    f_right = f(x0 + delta)
    f_left = f(x0 - delta)
    
    print(f"{0:<6} {'-':<12} {x0:<12.4f} {f0:<14.4f} {'-':<18} {'-':<24}")

    if f_right < f0:
        direction = 1
        x_prev, f_prev = x0, f0
        x_curr, f_curr = x0 + delta, f_right
    elif f_left < f0:
        direction = -1
        x_prev, f_prev = x0, f0
        x_curr, f_curr = x0 - delta, f_left
    else:
        a = x0 - delta
        b = x0 + delta
        print(f"\nFinal interval: [{a:.4f}, {b:.4f}]")
        return

    k = 1
    while f_curr < f_prev:
        print(f"{k:<6} {direction * delta:<12.4f} {x_curr:<12.4f} {f_curr:<14.4f} {'+':<18} {'-':<24}")
        
        x_prev, f_prev = x_curr, f_curr
        delta *= 2.0
        x_curr = x_curr + direction * delta
        f_curr = f(x_curr)
        k += 1

    if direction == 1:
        a = x_prev - delta/2
        b = x_curr
    else:
        a = x_curr
        b = x_prev + delta/2
        
    if a > b: a, b = b, a

    print(f"{k:<6} {direction * delta:<12.4f} {x_curr:<12.4f} {f_curr:<14.4f} {'-':<18} [{a:.4f}, {b:.4f}]")
    print(f"\nFinal interval: [{a:.4f}, {b:.4f}]")

if __name__ == "__main__":
    swann()