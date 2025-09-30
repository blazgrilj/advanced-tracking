# Exercise 4: Advanced Tracking

Author: Blaž Grilj

## Introduction

This exercise explores **advanced object tracking** using **Kalman filters** [1] and **particle filters**. Kalman filters model motion under linear assumptions, while particle filters handle nonlinear dynamics with multiple hypotheses. The goal is to implement and compare these methods on practical tracking tasks.

---

## Experiments

### Kalman Filter

* Tested three motion models: **Random Walk (RW)**, **Nearly Constant Velocity (NCV)**, and **Nearly Constant Acceleration (NCA)**.
* Performance depends on **process noise (q)** and **measurement noise (r)**.
* Higher-order models (velocity, acceleration) improve tracking of sharp turns and rapid motion.

### Particle Filter

* Used **NCV motion model**, 100 particles, 16 histogram bins, process noise q = 4, histogram update rate α = 0.05.
* Achieved **average overlap 0.50**, **34 failures**, **~94 FPS** on VOT2014 [2].
* Increasing particle count improves robustness slightly but reduces speed.
* Tested RW, NCV, NCA models; NCA shows slightly better accuracy but higher failure count and slower FPS.

---

## Conclusion

Kalman filters with higher-order models improve tracking in structured motion, while particle filters provide robust tracking under nonlinear dynamics. There is a trade-off between particle count, accuracy, and speed. Future improvements could involve **adaptive noise tuning** and **dynamic particle management**.

---

## References

[1] R. E. Kalman, “A new approach to linear filtering and prediction problems,” 1960.
[2] VOT, “Visual object tracking 2014,” [http://box.vicos.si/vot/vot2014.zip](http://box.vicos.si/vot/vot2014.zip).
