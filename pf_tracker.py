import numpy as np
import cv2
from utils.tracker import Tracker
from ex2_utils import get_patch, create_epanechnik_kernel, extract_histogram
from ex4_utils import sample_gauss
import sympy as sp

class ParticleFilterTracker(Tracker):
    def __init__(self):
        self.num_samples    = 200           # number of particles
        self.num_bins       = 16            # histogram bins per channel
        self.dt             = 1.0           # time step
        self.q              = 4            # process noise strength
        self.r              = 1.0           # measurement noise 
        self.sigma_weight   = 0.1           # weight sigma for Hellinger distance
        self.alpha          = 0.05          # histogram update rate

    def name(self):
        return 'pf'
    
    def make_ncv(self, dt=1.0, q=1.0, r=0.01):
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
    
    def make_rw(self, dt=1.0, q=0.01, r=0.01):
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

    def make_nca(self, dt=1.0, q=0.1, r=0.01):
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

    def initialize(self, image, region):
        # convert polygon to bbox if needed
        if len(region)==8:
            xs, ys = region[::2], region[1::2]
            x, y, w, h = np.min(xs), np.min(ys), np.ptp(xs), np.ptp(ys)
        else:
            x, y, w, h = region

        # set initial position and size
        cx, cy = int(x + w // 2), int(y + h // 2)
        self.position = (cx, cy)
        self.size = (int(w) | 1, int(h) | 1)

        # extract target histogram
        patch = get_patch(image, self.position, self.size)[0]
        self.kernel = create_epanechnik_kernel(self.size[0], self.size[1], 1)
        hist = extract_histogram(patch, self.num_bins, self.kernel)
        self.target_hist = hist / (hist.sum())

        # build motion model
        self.A, self.C, self.Q, self.R = self.make_ncv(self.dt, self.q, self.r)

        # initialize particles around initial position
        # rw model
        # mean = np.array([cx, cy], dtype=np.float32)
        # ncv model
        mean = np.array([cx, cy, 0, 0], dtype=np.float32)
        # nca model
        # mean = np.array([cx, cy, 0, 0, 0, 0], dtype=np.float32)
        self.particles = sample_gauss(mean, self.Q, self.num_samples)
        self.weights   = np.ones(self.num_samples, dtype=np.float32) / self.num_samples

    def track(self, image):
        weights_norm = self.weights / np.sum(self.weights)
        weights_cumsumed = np.cumsum(weights_norm)
        rand_samples = np.random.rand(self.num_samples, 1)
        sampled_idxs = np.digitize(rand_samples, weights_cumsumed)
        sampled_idxs = np.clip(sampled_idxs, 0, self.num_samples - 1)
        # rw model
        # particles_new = self.particles[sampled_idxs.flatten(), :].reshape(-1, 2)
        # ncv model
        particles_new = self.particles[sampled_idxs.flatten(), :].reshape(-1, 4)
        # nca model
        # particles_new = self.particles[sampled_idxs.flatten(), :].reshape(-1, 6)

        # 2) predict step: apply motion model + process noise
        # rw model
        # self.particles = (self.A @ particles_new.T).T + sample_gauss((0,0), self.Q, self.num_samples)
        # ncv model
        self.particles = (self.A @ particles_new.T).T + sample_gauss((0,0,0,0), self.Q, self.num_samples)
        # nca model
        # self.particles = (self.A @ particles_new.T).T + sample_gauss((0,0,0,0,0,0), self.Q, self.num_samples)

        # 3) measurement update: compute new weights
        new_w = np.zeros(self.num_samples, dtype=np.float32)
        for i, s in enumerate(self.particles):
            # extract patch at each particle's position
            patch = get_patch(image, (s[0], s[1]), self.size)[0]
            if patch.size == 0 or patch.shape[0] != self.size[1] or patch.shape[1] != self.size[0]:
                new_w[i] = 0
                continue
            h = extract_histogram(patch, self.num_bins, self.kernel)
            h = h / (h.sum())
            # Hellinger distance to target
            d = np.sqrt(1 - np.sum(np.sqrt(h * self.target_hist)))
            new_w[i] = np.exp(-0.5 * (d / self.sigma_weight)**2)
        self.weights = new_w / (new_w.sum())

        # 4) estimate new state as weighted mean
        state = np.sum(self.particles * self.weights[:, np.newaxis], axis=0)
        cx, cy = state[0], state[1]

        # update the target histogram using the new patch
        patch = get_patch(image, (cx, cy), self.size)[0]
        
        final_h = extract_histogram(patch, self.num_bins, self.kernel)
        final_h = final_h / np.sum(final_h)

        self.target_hist = (1 - self.alpha) * self.target_hist + self.alpha * final_h

        self.position = (int(cx - self.size[0]//2), int(cy - self.size[1]//2))
        # return updated bounding box
        return (self.position[0], self.position[1],
                self.size[0], self.size[1])

