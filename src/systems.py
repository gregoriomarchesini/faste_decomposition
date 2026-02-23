import casadi as ca
import numpy as np

class System:
    def __init__(self, n_x: int, n_u: int):
        self.n_x = n_x
        self.n_u = n_u
        self.dt  = 0.1
        

    def next(self, x: ca.SX, u: ca.SX, dt: float) -> ca.SX:
        """
        Compute the next state of the system given the current state and control inputs.
        """
        raise NotImplementedError("This method should be implemented by subclasses.")
    
    def A_linearized(self, x_0: np.ndarray, u_0: np.ndarray) -> ca.SX:
        """
        Compute the Jacobian of the system dynamics with respect to the state.
        """
        x: ca.SX = ca.SX.sym('x', self.n_x)
        u: ca.SX = ca.SX.sym('u', self.n_u)

        A_fun = ca.Function('A_fun', [x, u], [ca.jacobian(self.next(x, u), x) ])
        return A_fun(x_0, u_0)
    
    def B_linearized(self, x_0: np.ndarray, u_0: np.ndarray) -> ca.SX:
        """
        Compute the Jacobian of the system dynamics with respect to the control inputs.
        """
        x: ca.SX = ca.SX.sym('x', self.n_x)
        u: ca.SX = ca.SX.sym('u', self.n_u)

        B_fun = ca.Function('B_fun', [x, u], [ ca.jacobian(self.next(x, u), u)])
        return B_fun(x_0, u_0)



class Unicycle(System):
    def __init__(self, look_ahead: float):
        self.look_ahead = look_ahead
        self.dt         = 0.1
        super().__init__(n_x=3, n_u=2)

    def next(self,x: ca.SX, u: ca.SX) -> ca.SX:
        """
        Compute the next state of the robot given the current state and control inputs.
        """
        v, omega = u[0], u[1]
        theta    = x[2]
        dx       = ca.vertcat(v * ca.cos(theta) + self.look_ahead * omega * ca.sin(theta), v * ca.sin(theta) - self.look_ahead * omega * ca.cos(theta), omega)
        return x + dx * self.dt
    

def controllability_gramian(A, B, T: int) -> ca.SX:
    """
    Compute the controllability Gramian of the system over a time horizon T.
    """
    # Pre-calculate B @ B.T
    BBT = B @ B.T
    
    # Sum the terms: A^k * BBT * (A^T)^k
    n = A.shape[0]
    Wc = np.zeros((n, n))
    for k in range(int(T)):
        Ak = np.linalg.matrix_power(A, k)
        Wc += Ak @ BBT @ Ak.T

    return Wc