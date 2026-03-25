import numpy as np

def f1(x):
    x1, x2 = x[0], x[1]
    return 100 * (x2 - x1**2)**2 + 5 * (1 - x1)**2

def grad_f1(x):
    x1, x2 = x[0], x[1]
    df_dx1 = -400 * x1 * (x2 - x1**2) - 10 * (1 - x1)
    df_dx2 = 200 * (x2 - x1**2)
    return np.array([df_dx1, df_dx2])

def hessian_f1(x):
    x1, x2 = x[0], x[1]
    
    h11 = -400 * (x2 - x1**2) + 800 * x1**2 + 10
    h12 = -400 * x1
    h21 = -400 * x1
    h22 = 200
    
    return np.array([[h11, h12], [h21, h22]])

def f2(x):
    x1, x2 = x[0], x[1]
    return (x1**2 + x2 - 11)**2 + (x1 + x2**2 - 7)**2

def grad_f2(x):
    x1, x2 = x[0], x[1]
    df_dx1 = 4 * x1 * (x1**2 + x2 - 11) + 2 * (x1 + x2**2 - 7)
    df_dx2 = 2 * (x1**2 + x2 - 11) + 4 * x2 * (x1 + x2**2 - 7)
    return np.array([df_dx1, df_dx2])

def hessian_f2(x):
    x1, x2 = x[0], x[1]
    
    h11 = 4 * (x1**2 + x2 - 11) + 8 * x1**2 + 2
    h12 = 4 * x1 + 4 * x2
    h21 = 4 * x1 + 4 * x2
    h22 = 2 + 4 * (x1 + x2**2 - 7) + 8 * x2**2
    
    return np.array([[h11, h12], [h21, h22]])

def line_search_armijo(f, grad_f, x, d, alpha0=1.0, c=1e-4, rho=0.5):
    alpha = alpha0
    f0 = f(x)
    grad = grad_f(x)
    slope = np.dot(grad, d)
    
    while f(x + alpha * d) > f0 + c * alpha * slope:
        alpha *= rho
        if alpha < 1e-12:
            break
    
    return alpha

def newton_method(f, grad_f, hessian_f, x_start, tol=1e-6, max_iter=1000):

    x_current = np.array(x_start, dtype=float)
    
    for iteration in range(max_iter):
        grad = grad_f(x_current)
        norm_grad = np.linalg.norm(grad)
        
        if norm_grad < tol:
            break
        
        H = hessian_f(x_current)
        
        try:
            d = np.linalg.solve(H, -grad)
        except np.linalg.LinAlgError:
            d = -grad
        
        alpha = line_search_armijo(f, grad_f, x_current, d)
        
        x_next = x_current + alpha * d
        
        if np.linalg.norm(x_next - x_current) < tol:
            x_current = x_next
            break
        
        x_current = x_next
    
    return x_current, f(x_current), iteration

if __name__ == "__main__":
    x0 = np.array([-1.0, 1.0])
    x1 = np.array([-3.0, -2.0])
    
    print("Минимизация функции 1 (Метод Ньютона)")
    x_opt1, f_opt1, iters1 = newton_method(f1, grad_f1, hessian_f1, x_start=x0, max_iter=1000)
    print(f"Точка минимума: {x_opt1}")
    print(f"Значение функции: {f_opt1:.6f}")
    print(f"Количество итераций: {iters1}\n")
    
    print("Минимизация функции 2 (Метод Ньютона)")
    x_opt2, f_opt2, iters2 = newton_method(f2, grad_f2, hessian_f2, x_start=x1, max_iter=1000)
    print(f"Точка минимума: {x_opt2}")
    print(f"Значение функции: {f_opt2:.6f}")
    print(f"Количество итераций: {iters2}\n")
