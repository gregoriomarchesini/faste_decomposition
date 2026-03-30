import time
import casadi as ca
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

class System:
    def __init__(self, n_x: int, n_u: int):
        self.n_x = n_x
        self.n_u = n_u
        self.dt = 0.1

    def next(self, x: ca.SX, u: ca.SX) -> ca.SX: # Removed dt from signature to match usage
        raise NotImplementedError()
    
    def get_linearized_matrices(self, x_0, u_0):
        x = ca.SX.sym('x', self.n_x)
        u = ca.SX.sym('u', self.n_u)
        
        # Define the symbolic expression
        f_expr = self.next(x, u)
        
        # Create CasADi functions for Jacobians
        A_fun = ca.Function('A', [x, u], [ca.jacobian(f_expr, x)])
        B_fun = ca.Function('B', [x, u], [ca.jacobian(f_expr, u)])
        
        A = np.array(A_fun(x_0, u_0))
        B = np.array(B_fun(x_0, u_0))
        return A, B

class Unicycle(System):
    def __init__(self, look_ahead: float):
        super().__init__(n_x=3, n_u=2)
        self.look_ahead = look_ahead

    def next(self, x: ca.SX, u: ca.SX) -> ca.SX:
        v, omega = u[0], u[1]
        theta = x[2]
        
        dx = ca.vertcat(
            v * ca.cos(theta) - self.look_ahead * omega * ca.sin(theta),
            v * ca.sin(theta) + self.look_ahead * omega * ca.cos(theta),
            omega
        )
        return x + dx * self.dt

def controllability_gramian(A, B, T: int):
    n = A.shape[0]
    Wc = np.zeros((n, n))
    BBT = B @ B.T
    
    for k in range(T):
        Ak = np.linalg.matrix_power(A, k)
        Wc += Ak @ BBT @ Ak.T
    return Wc


def analytical_minimum_energy_control(A, B, x0, xf, T):
    n = A.shape[0]
    Wc = controllability_gramian(A, B, T)
    
    if np.linalg.matrix_rank(Wc) < n:
        raise ValueError("System is not controllable over the given horizon.")
    
    Wc_inv = np.linalg.inv(Wc)
    u_opt = B.T @ np.linalg.matrix_power(A.T, T-1) @ Wc_inv @ (xf - np.linalg.matrix_power(A, T) @ x0)
    return u_opt


if __name__ == "__main__":
    # --- Benchmark ---
    # Initialize Unicycle system
    sys = Unicycle(look_ahead=0.1)
    x0 = np.array([0, 0, 0])
    u0 = np.array([1., 0.0])
    A, B = sys.get_linearized_matrices(x0, u0)

    T_horizon = 100

    # Timing Power Method
    start = time.perf_counter()
    Wc_pow = controllability_gramian(A, B, T_horizon)
    end = time.perf_counter()
    print(f"Power Method Time: {(end - start)*1000:.4f} ms")
