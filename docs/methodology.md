# Mathematical Formulation & Numerical Methodology

## 1. Two-Dimensional Hess–Smith Source–Vortex Panel Method

The airfoil contour is discretized into $N$ clockwise-ordered straight panels using cosine clustering in chordwise coordinate $\beta \in [0, \pi]$:

$$x(\beta) = \frac{1}{2}(1 - \cos\beta)$$

For NACA 4-digit sections, the thickness distribution uses the closed trailing-edge quartic coefficient $a_4 = -0.1036$:

$$y_t(x) = \frac{t}{0.20}\left(0.2969\sqrt{x} - 0.1260x - 0.3516x^2 + 0.2843x^3 - 0.1036x^4\right)$$

Each panel $j$ carries a constant source density $q_j$ and shares a global bound vortex sheet strength $\gamma$. Enforcing zero normal velocity $\mathbf{V} \cdot \mathbf{n}_i = 0$ at all $N$ panel midpoints together with the trailing-edge Kutta condition $V_{t,1} + V_{t,N} = 0$ yields the $(N+1) \times (N+1)$ dense linear system solved via LU factorization (`scipy.linalg.solve`):

$$\begin{bmatrix} A_{nn} & \sum_j A_{nt,ij} \\ B_{tn,1j} + B_{tn,Nj} & \sum_j (B_{tt,1j} + B_{tt,Nj}) \end{bmatrix} \begin{bmatrix} \mathbf{q} \\ \gamma \end{bmatrix} = \begin{bmatrix} \sin(\theta_i - \alpha) \\ -[\cos(\theta_1 - \alpha) + \cos(\theta_N - \alpha)] \end{bmatrix}$$

Surface pressure coefficients follow Bernoulli's equation $C_{p,i} = 1 - V_{t,i}^2$, and sectional lift is evaluated both from Kutta–Joukowski circulation ($C_l = 2\gamma\sum_j S_j$) and direct pressure integration.

---

## 2. Three-Dimensional Finite-Wing, Flap & Stopped-Rotor Drag Polars

For wing aspect ratio $AR = 8.0$, the aircraft drag coefficient in cruise, climb ($\delta_f = 15^\circ$), and approach ($\delta_f = 30^\circ$) is modelled as:

$$C_D(C_L) = C_{D0,\text{airframe}} + \Delta C_{D0,\text{stopped}} + \Delta C_{D0,\text{flap}} + k_{\text{visc}}(C_L - C_{L,\text{shift}})^2 + \frac{C_L^2}{\pi \, AR \, e_{\text{eff}}}$$

where $\Delta C_{D0,\text{stopped}} = 0.0045$ accounts for six locked/feathered lift-rotor pylons and blades in wing-borne cruise.

---

## 3. Coupled Fixed-Point Multidisciplinary Sizing

Given target hover disk loading $DL = W / A_{\text{disk}}$ and wing loading $W/S$, the solver finds the converged maximum take-off mass $M_0^*$ satisfying:

$$R(M_0) = M_0 - \left( M_{\text{OEW}}(M_0, S, A_{\text{disk}}, P_{\text{inst}}) + M_{\text{batt}}(M_0, S, A_{\text{disk}}) + M_{\text{payload}} \right) = 0$$

using Brent's root-finding method (`scipy.optimize.brentq`) over $[1200, 12000]\text{ kg}$.

Hover electrical power includes rotor-wing download/interference factor $k_{\text{int}} = 1.045$, rotor Figure of Merit $FM = 0.74$, and cascaded bus-to-shaft efficiency $\eta_{\text{elec}} = \eta_{\text{inv}} \eta_{\text{mot}} \eta_{\text{gear/cable}} \approx 0.9027$:

$$P_{\text{hov,elec}} = \frac{(k_{\text{int}} W)^{3/2}}{FM \, \eta_{\text{elec}} \sqrt{2 \rho A_{\text{disk}}}}$$

Nameplate battery pack energy incorporates maximum usable depth of discharge $\text{DoD}_{\max} = 0.80$:

$$E_{\text{pack}} = \frac{E_{\text{mission}} + E_{\text{reserve}}}{\text{DoD}_{\max}}, \qquad M_{\text{batt}} = \frac{1000 \, E_{\text{pack}}}{e_{\text{pack}}}$$

---

## 4. Coupled 800 V Li-Ion Pack Electro-Thermal ODE Model

The 7-segment ConOps + reserve mission is discretized onto a 1-second grid. At each step, internal DC resistance follows an Arrhenius temperature relation:

$$R_{\text{eff}}(T) = R_{25^\circ\text{C}} \exp\!\left[\frac{E_a}{R_u}\left(\frac{1}{T + 273.15} - \frac{1}{298.15}\right)\right]$$

For electrical bus power demand $P(t)$, pack current $I(t)$ satisfies the quadratic power closure $P = I(V_{\text{oc}}(\text{SoC}) - I R_{\text{eff}})$:

$$I(t) = \frac{V_{\text{oc}} - \sqrt{V_{\text{oc}}^2 - 4 R_{\text{eff}} P(t)}}{2 R_{\text{eff}}}$$

State of charge and core cell temperature evolve via:

$$\frac{d(\text{SoC})}{dt} = -\frac{I(t)}{3600 \, Q_{\text{Ah}}}, \qquad m_c c_p \frac{dT}{dt} = I(t)^2 R_{\text{eff}}(T) - UA \max(T - T_{\text{amb}}, 0)$$
