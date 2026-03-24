import numpy as np

def f1(x):

    x1, x2 = x[0], x[1]
    return 100 * (x2 - x1**2)**2 + 5 * (1 - x1)**2

def grad_f1(x):

    x1, x2 = x[0], x[1]
    df_dx1 = -400 * x1 * (x2 - x1**2) - 10 * (1 - x1)
    df_dx2 = 200 * (x2 - x1**2)
    return np.array([df_dx1, df_dx2])

def f2(x):
    x1, x2 = x[0], x[1]
    return (x1**2 + x2 - 11)**2 + (x1 + x2**2 - 7)**2

def grad_f2(x):
    x1, x2 = x[0], x[1]
    df_dx1 = 4 * x1 * (x1**2 + x2 - 11) + 2 * (x1 + x2**2 - 7)
    df_dx2 = 2 * (x1**2 + x2 - 11) + 4 * x2 * (x1 + x2**2 - 7)
    return np.array([df_dx1, df_dx2])

def gradient_descent(f, grad_f, x_start, learning_rate=0.001, tol=1e-6, max_iter=10000):

    x_current = np.array(x_start, dtype=float)
    
    for iteration in range(max_iter):
        grad = grad_f(x_current)
        
        norm_grad = np.linalg.norm(grad)
        if norm_grad < tol:
            break
            
        x_next = x_current - learning_rate * grad
        
        if np.linalg.norm(x_next - x_current) < tol:
            x_current = x_next
            break
            
        x_current = x_next

    return x_current, f(x_current), iteration

if __name__ == "__main__":

    x0 = np.array([-1.0, 1.0])
    
    print("Минимизация функции 1 (Градиентный спуск)")
    # Для Розенброка-подобных функций часто требуется маленький шаг, чтобы не было расхождения
    x_opt1, f_opt1, iters1 = gradient_descent(f1, grad_f1, x_start=x0, learning_rate=0.001, max_iter=20000)
    print(f"Точка минимума: {x_opt1}")
    print(f"Значение функции: {f_opt1:.6f}")
    print(f"Количество итераций: {iters1}\n")
    
    print("Минимизация функции 2 (Градиентный спуск)")
    x_opt2, f_opt2, iters2 = gradient_descent(f2, grad_f2, x_start=x0, learning_rate=0.01)
    print(f"Точка минимума: {x_opt2}")
    print(f"Значение функции: {f_opt2:.6f}")
    print(f"Количество итераций: {iters2}")
