import numpy as np
from scipy.integrate import solve_ivp
import pendulum_library as pendulum
import matplotlib.pyplot as plt


#top bob released from 1 degree
g, L, m = 9.81, 1.0, 1.0                  
th0 = np.radians([1.0, 0.0])  

#1000s interval, 1/20s increments
fs, T = 20, 1000                             
t = np.arange(0, T, 1 / fs)

y0 = np.column_stack((
    th0,
    np.zeros(2))).ravel()
    
# Inputs to solve_ivp for motion as a tuple
motion_args = (2, np.full(2, m), np.zeros(2), np.full(2, L), np.zeros(2), np.full(2, L), th0, None, g, False, False, True, None, False, 0.0, 0.3, 0)

solution = solve_ivp(pendulum.motion, (0, T), y0, t_eval=t,
                method="DOP853", rtol=1e-10, atol=1e-12, args=motion_args)
                
theta1 = solution.y[0]

amp = np.abs(np.fft.rfft(theta1))
omega = 2 * np.pi * np.fft.rfftfreq(len(theta1), 1 / fs)


low = omega < 4
high = omega >= 4

#slow and fast mode frequencies from out simulation
w_slow = omega[low][np.argmax(amp[low])]
w_fast = omega[high][np.argmax(amp[high])]

#analytical slow and fast mode frequencies
th_slow = np.sqrt(g / L * (2 - np.sqrt(2)))
th_fast = np.sqrt(g / L * (2 + np.sqrt(2)))

#error
err_slow = abs(w_slow - th_slow) / th_slow * 100
err_fast = abs(w_fast - th_fast) / th_fast * 100

print(f"slow mode error: {err_slow:.3f}%")
print(f"fast mode error: {err_fast:.3f}%")

#plotting
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.plot(omega, amp)
ax1.axvline(th_slow, color="r", linestyle="--")
ax1.set_xlim(2.2, 2.6)
ax1.set_title("slow mode")
ax1.set_xlabel("frequency (rad/s)")
ax1.set_ylabel("FFT amplitude")

ax2.plot(omega, amp)
ax2.axvline(th_fast, color="r", linestyle="--")
ax2.set_xlim(5.6, 6.0)
ax2.set_title("fast mode")
ax2.set_xlabel("frequency (rad/s)")
ax2.set_ylabel("FFT amplitude")

plt.show()