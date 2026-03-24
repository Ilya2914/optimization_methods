import numpy as np

def f1(x):
    x1, x2 = x[0], x[1]
    return 100 * (x2 - x1**2)**2 + 5 * (1 - x1)**2

def f2(x):
    x1, x2 = x[0], x[1]
    return (x1**2 + x2 - 11)**2 + (x1 + x2**2 - 7)**2

def nelder_mead(f, x_start, step=0.1, alpha=1.0, gamma=2.0, rho=0.5, sigma=0.5, tol=1e-6, max_iter=1000):

    n = len(x_start)
    simplex = np.zeros((n + 1, n))
    simplex[0] = x_start
    for i in range(n):
        point = np.copy(x_start)
        point[i] = point[i] + step
        simplex[i + 1] = point

    for iteration in range(max_iter):

        f_values = np.array([f(x) for x in simplex])
        
        indices = np.argsort(f_values)
        simplex = simplex[indices]
        f_values = f_values[indices]
        

        if np.std(f_values) < tol:
            break
            
        x_best = simplex[0]
        x_worst = simplex[-1]
        
        x_center = np.mean(simplex[:-1], axis=0)
        
        x_ref = x_center + alpha * (x_center - x_worst)
        f_ref = f(x_ref)
        
        if f_values[0] <= f_ref < f_values[-2]:
            simplex[-1] = x_ref
            continue
            
        if f_ref < f_values[0]:
            x_exp = x_center + gamma * (x_ref - x_center)
            f_exp = f(x_exp)
            if f_exp < f_ref:
                simplex[-1] = x_exp
            else:
                simplex[-1] = x_ref
            continue
            
        if f_ref >= f_values[-2]:
            if f_ref < f_values[-1]:
                # Внешнее сжатие
                x_con = x_center + rho * (x_ref - x_center)
                f_con = f(x_con)
                if f_con <= f_ref:
                    simplex[-1] = x_con
                    continue
            else:
                # Внутреннее сжатие
                x_con = x_center - rho * (x_center - x_worst)
                f_con = f(x_con)
                if f_con < f_values[-1]:
                    simplex[-1] = x_con
                    continue
                    
        # Глобальное сжатие (shrink)
        for i in range(1, len(simplex)):
            simplex[i] = x_best + sigma * (simplex[i] - x_best)

    return simplex[0], f(simplex[0]), iteration

if __name__ == "__main__":

    x0 = np.array([-1.0, 1.0])
    
    print("Минимизация функции 1")
    x_opt1, f_opt1, iters1 = nelder_mead(f1, x_start=x0)
    print(f"Точка минимума: {x_opt1}")
    print(f"Значение функции: {f_opt1:.6f}")
    print(f"Количество итераций: {iters1}\n")
    
    print(" Минимизация функции 2")
    x_opt2, f_opt2, iters2 = nelder_mead(f2, x_start=x0)
    print(f"Точка минимума: {x_opt2}")
    print(f"Значение функции: {f_opt2:.6f}")
    print(f"Количество итераций: {iters2}")
