import casadi as ca
import numpy as np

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


def simulate_minimum_energy_path_linear_fast(system,
                                             x_start,
                                             x_final,
                                             total_steps: int,
                                             segment_length: int):
    """
    Pure piecewise-linear minimum-energy approximation.
    No nonlinear propagation inside segments.
    """

    if total_steps % segment_length != 0:
        raise ValueError("total_steps must be divisible by segment_length.")

    current_x = x_start.copy()
    trajectory = [current_x.copy()]
    total_energy = 0.0

    num_segments = total_steps // segment_length

    print(f"{'Segment':<8} | {'Remaining T':<12} | {'State':<30}")
    print("-" * 75)

    for seg in range(num_segments):

        T_remaining = total_steps - seg * segment_length

        # Linearize once
        u_nom = np.array([0.1, 0.0])  # Nominal control (can be improved with a better guess)
        A, B = system.get_linearized_matrices(current_x, u_nom)

        # Solve linear minimum energy problem
        u_full, A_powers = minimum_energy_sequence_fast(
            A, B, current_x, x_final, T_remaining
        )

        # Take first segment_length controls
        u_segment = u_full[:segment_length]

        # ----- CLOSED-FORM STATE PROPAGATION -----
        L = segment_length

        x_new = A_powers[L] @ current_x

        for k in range(L):
            x_new += A_powers[L-1-k] @ B @ u_segment[k]

        current_x = x_new
        trajectory.append(current_x.copy())

        # Energy
        for u in u_segment:
            total_energy += float(u.T @ u)

        state_str = f"[{current_x[0]:.3f}, {current_x[1]:.3f}, {current_x[2]:.3f}]"
        print(f"{seg+1:<8} | {T_remaining:<12} | {state_str:<30}")

    print("-" * 75)
    print(f"Final state: {current_x}")
    print(f"Total energy: {total_energy:.6f}")

    return trajectory, total_energy

def minimum_energy_sequence_fast(A, B, x0, xf, N):
    n = A.shape[0]

    # Precompute A powers iteratively
    A_powers = [np.eye(n)]
    for k in range(1, N + 1):
        A_powers.append(A @ A_powers[-1])

    # Build Gramian using same powers
    Wc = np.zeros((n, n))
    for k in range(N):
        Ak = A_powers[k]
        Wc += Ak @ B @ B.T @ Ak.T

    Wc_inv = np.linalg.inv(Wc)

    phi_N = A_powers[N]
    diff = xf - phi_N @ x0

    u_seq = []

    for k in range(N):
        AkT = A_powers[N - 1 - k].T
        u_k = B.T @ AkT @ Wc_inv @ diff
        u_seq.append(u_k)

    return u_seq, A_powers

if __name__ == "__main__":
    robot = Unicycle(look_ahead=0.5)

    x_start = np.array([0.0, 0.0, 0.0])
    x_final = np.array([-2.0, 2.0, 0.0])

    total_steps = 200
    segment_length = 200   # 10 linearizations
    
    import time 
    start_time = time.time()
    path, energy = simulate_minimum_energy_path_linear_fast(
        robot,
        x_start,
        x_final,
        total_steps,
        segment_length
    )
    end_time = time.time()
    print(f"Simulation completed in {end_time - start_time:.2f} seconds.")