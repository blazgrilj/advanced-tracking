import numpy as np
import math
import matplotlib.pyplot as plt
import sympy as sp
from sympy.interactive.printing import init_printing

from ex4_utils import kalman_step

def make_rw(dt=1.0, q=0.01, r=0.01):
    T, Q = sp.symbols('T Q')
    F = sp.Matrix([[0, 0],[0, 0]])
    F_i = sp.exp(F * T)
    L = sp.Matrix([[1, 0], [0, 1]])
    A = np.array(F_i, dtype=np.float32) # making it identity matrix 
    C = np.eye(2, dtype=np.float32)
    Q_i = sp.integrate((F_i * L) * Q * (F_i * L).T, (T, 0, T))
    Q = np.array(Q_i.subs({T:dt, Q:q})).astype(np.float32)
    R = r * np.eye(2, dtype=np.float32)
    return A, C, Q, R


def make_ncv(dt=1.0, q=1.0, r=0.01):
    T, Q = sp.symbols('T Q')
    F = sp.Matrix([[0, 0, 1, 0,],
                    [0, 0, 0, 1],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0]])
    F_i = sp.exp(F * T)
    L = sp.Matrix([[0, 0],
                    [0, 0],
                    [1, 0],
                    [0, 1]])
    A = np.array(F_i.subs({T:dt})).astype(np.float32)
    C = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ], dtype=np.float32)
    Q_i = sp.integrate((F_i * L) * Q * (F_i * L).T, (T, 0, T))
    Q = np.array(Q_i.subs({T:dt, Q:q})).astype(np.float32)
    R = r * np.eye(2, dtype=np.float32)
    return A, C, Q, R


def make_nca(dt=1.0, q=0.1, r=0.01):
    T, Q = sp.symbols('T Q')
    F = sp.Matrix([[0, 0, 1, 0, 0, 0],
                    [0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 1, 0],
                    [0, 0, 0, 0, 0, 1],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0]])
    F_i = sp.exp(F * T)
    L = sp.Matrix([[0, 0],
                    [0, 0],
                    [0, 0],
                    [0, 0],
                    [1, 0],
                    [0, 1]])
    
    A = np.array(F_i.subs({T:dt})).astype(np.float32)
    C = np.array([[1, 0, 0, 0, 0, 0],
                 [0, 1, 0, 0, 0, 0]], dtype=np.float32)
    Q_i = sp.integrate((F_i * L) * Q * (F_i * L).T, (T, 0, T))
    Q = np.array(Q_i.subs({T:dt, Q:q})).astype(np.float32)
    R = r * np.eye(2, dtype=np.float32)
    return A, C, Q, R

# pretty‐print setup (optional)
init_printing(use_unicode=False, wrap_line=False)

# --- True spiral trajectory ---
N = 40
v = np.linspace(5 * math.pi, 0, N)
x = np.cos(v) * v
y = np.sin(v) * v

# --- Parameter combos & models ---
combos = [(100,1), (5,1), (1,1), (1,5), (1,100)]
models = [
    ("Random Walk", make_rw),
    ("NCV", make_ncv),
    ("NCA", make_nca)
]

# --- Create 3×5 grid of subplots ---
fig, axes = plt.subplots(3, 5, figsize=(20, 12), tight_layout=True)

for i, (model_name, make_model) in enumerate(models):
    for j, (q, r) in enumerate(combos):
        ax = axes[i, j]

        # Plot the “measurements” in red (dots + line)
        ax.scatter(x, y, c='red', s=20, label='Observations')
        ax.plot(x, y, c='red', linewidth=1)

        # Run Kalman filter
        A, C, Q_mat, R_mat = make_model(dt=1.0, q=q, r=r)
        state = np.zeros(A.shape[0], dtype=np.float32)
        state[0], state[1] = x[0], y[0]
        P = np.eye(A.shape[0], dtype=np.float32)
        sx, sy = np.zeros_like(x), np.zeros_like(y)
        sx[0], sy[0] = x[0], y[0]

        for t in range(1, N):
            z = np.array([[x[t]], [y[t]]], dtype=np.float32)
            state, P, _, _ = kalman_step(A, C, Q_mat, R_mat, z, state.reshape(-1,1), P)
            sx[t], sy[t] = state[0], state[1]

        # Plot the filtered estimate in blue (line + points)
        ax.plot(sx, sy, c='blue', linewidth=1.5, label='Filtered')
        ax.scatter(sx, sy, c='blue', s=15)

        ax.set_title(f'{model_name}: q={q}, r={r}', fontsize=10)

#plt.suptitle('Kalman Filter: 3 Models × 5 Noise Settings', fontsize=18)
# save to pdf
plt.savefig('kalman_filter.pdf', bbox_inches='tight')
plt.show()

def rectangle_path(N=40):
    # 4 sides, equal length
    side = N // 4
    corners = np.array([[0,0],[4,0],[4,2],[0,2],[0,0]], dtype=float)
    pts = []
    for i in range(4):
        p0, p1 = corners[i], corners[i+1]
        for t in np.linspace(0,1,side, endpoint=False):
            pts.append(p0 + t*(p1-p0))
    pts = np.array(pts)
    return pts[:,0], pts[:,1]

def zigzag_path(N=40):
    x = np.linspace(0,4,N)
    y = np.where(np.arange(N)%2==0, 1.0, -1.0)
    return x, y

import numpy as np
import matplotlib.pyplot as plt
import sympy as sp

# placeholder kalman_step if ex4_utils not available
try:
    from ex4_utils import kalman_step
except ImportError:
    def kalman_step(A, C, Q, R, z, x, P):
        x_pred = A.dot(x)
        P_pred = A.dot(P).dot(A.T) + Q
        S = C.dot(P_pred).dot(C.T) + R
        K = P_pred.dot(C.T).dot(np.linalg.inv(S))
        x_upd = x_pred + K.dot(z - C.dot(x_pred))
        P_upd = (np.eye(P.shape[0]) - K.dot(C)).dot(P_pred)
        return x_upd.flatten(), P_upd, None, None

# model factories (make_rw, make_ncv, make_nca) assumed defined as before

# two trajectories
trajectories = [
    ("Rectangle", rectangle_path),
    ("Zigzag",    zigzag_path)
]

# two (q,r) settings
combos = [(50,1), (1,50)]

# three motion models
models = [
    ("Random Walk", make_rw),
    ("NCV",         make_ncv),
    ("NCA",         make_nca),
]

# one figure with 3 rows (models) × 4 columns (2 combos × 2 trajectories)
fig, axes = plt.subplots(
    nrows = len(models),
    ncols = len(combos) * len(trajectories),
    figsize = (20, 12),
    tight_layout = True
)

for i, (model_name, make_model) in enumerate(models):
    for t, (traj_name, traj_fn) in enumerate(trajectories):
        x, y = traj_fn(N=40)
        for j, (q, r) in enumerate(combos):
            col = t * len(combos) + j
            ax = axes[i, col]
            
            # plot observations
            ax.scatter(x, y, c='red', s=20, label='Observations')
            ax.plot(x, y, c='red', linewidth=1)
            
            # run Kalman filter
            A, C, Q_mat, R_mat = make_model(dt=1.0, q=q, r=r)
            state = np.zeros(A.shape[0], dtype=np.float32)
            state[0], state[1] = x[0], y[0]
            P = np.eye(A.shape[0], dtype=np.float32)
            sx, sy = np.zeros_like(x), np.zeros_like(y)
            sx[0], sy[0] = x[0], y[0]
            
            for k in range(1, len(x)):
                z = np.array([[x[k]], [y[k]]], dtype=np.float32)
                state, P, _, _ = kalman_step(
                    A, C, Q_mat, R_mat,
                    z, state.reshape(-1,1), P
                )
                sx[k], sy[k] = state[0], state[1]
            
            # plot filtered
            ax.plot(sx, sy, c='blue', linewidth=1.5, label='Filtered')
            ax.scatter(sx, sy, c='blue', s=15)
           
            ax.set_title(f"{model_name}: q={q}, r={r}", fontsize=10)
            

#fig.suptitle("Kalman Filter on Rectangle & Zigzag — two noise settings", fontsize=16, y=1.02)
plt.savefig('kalman_filter_trajectories.pdf', bbox_inches='tight')
plt.show()
