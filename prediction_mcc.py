import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# 1. PARAMÈTRES DU PROTOTYPE (N=250, V=10 V, m=25 g, repère ~1150 rpm)
# =============================================================================
params = {
    # Géométrie et bobinage
    "p": 1,               # Paires de pôles
    "d": 1,               # Paires de dérivations
    "N": 250,             # Nombre de spires
    "B": 0.01,            # Champ magnétique utile [T]
    "L_bob": 0.055,       # Dimension active 1 [m]
    "l_bob": 0.055,       # Dimension active 2 [m]

    # Paramètres électriques
    "R": 4.8,             # Résistance totale induit + contacts [Ohm]
    "delta_Vb": 0.4,      # Chute de tension aux balais [V]
    "V": 10.0,            # Tension d'alimentation [V]

    # Paramètres mécaniques
    "m": 0.025,           # Masse suspendue : 25 g = 0.025 kg
    "g": 9.81,            # Gravité [m/s^2]
    "r": 0.0029,          # Rayon du tambour [m] (~2.9 mm)
    "rapport": 3.0,       # Rapport de réduction par courroie
    "J": 2.918230e-06,    # Moment d'inertie parties tournantes moteur [kg.m^2]
    "J_tambour": 0.0,     # Moment d'inertie propre du tambour [kg.m^2] (0 par défaut)
    "C_sec_tot": 0.0,     # Couple de frottements secs total [N.m]
    "C_sec1": 1.50e-06,
    "C_sec2": 0.0,
    "stp": 0.0,           # Paramètre stp (valeur nulle pour l'instant)

    # Séquence d'essai
    "t_coupure": 8.0,        # Coupure de l'alimentation à 8 s [s]
    "dt_arret_cible": 1.81,  # Temps d'arrêt moyen mesuré après coupure [s]
    "rpm_cible": 1150.0,     # Vitesse moteur relevée [tr/min] (utilisée si ajuster_k_phi=True)
}

params["C_sec_tot"] = params["C_sec1"] + params["C_sec2"]


def estimer_k_phi_depuis_vitesse(
    V: float,
    delta_Vb: float,
    R: float,
    C_res: float,
    omega_cible: float,
) -> float | None:
    """Estime K*Phi (en N.m/A) pour atteindre omega_cible en régime permanent."""
    V_eff = V - delta_Vb
    if omega_cible <= 0 or V_eff <= 0:
        return None
    a = omega_cible
    b = -V_eff
    c = R * C_res
    disc = b**2 - 4.0 * a * c
    if disc < 0:
        return None
    x = (-b + np.sqrt(disc)) / (2.0 * a)
    return float(x) if x > 0 else None


def simuler_essai(p: dict, t: np.ndarray, ajuster_k_phi: bool = False) -> dict:
    r = p["r"]
    k_red = p["rapport"]
    m = p["m"]
    g = p["g"]
    R = p["R"]
    V_eff = max(0.0, p["V"] - p["delta_Vb"])

    J_tambour = p.get("J_tambour", 0.0)
    J_eq = p["J"] + (J_tambour + m * r**2) / (k_red**2)
    C_ch = (m * g * r) / k_red
    C_res = C_ch + p["C_sec_tot"]

    N_s = 2 * p["N"]
    K = (p["p"] * N_s) / (p["d"] * np.pi)
    Phi = p["B"] * (p["L_bob"] * p["l_bob"])
    K_Phi = K * Phi

    if ajuster_k_phi:
        omega_cible = p["rpm_cible"] * 2.0 * np.pi / 60.0
        k_est = estimer_k_phi_depuis_vitesse(p["V"], p["delta_Vb"], R, C_res, omega_cible)
        if k_est is not None:
            K_Phi = k_est

    if K_Phi <= 0 or R <= 0 or J_eq <= 0:
        zeros = np.zeros_like(t)
        return {
            "Omega": zeros,
            "v": zeros,
            "h": zeros,
            "i": zeros,
            "K_Phi": K_Phi,
            "tau": 0.0,
            "omega_0": 0.0,
            "h_at_8s": 0.0,
            "h_final": 0.0,
            "t_arret": 0.0,
            "C_res": C_res,
            "J_eq": J_eq,
        }

    tau = (R * J_eq) / (K_Phi**2)
    alpha = (V_eff / K_Phi) - (R * C_res) / (K_Phi**2)

    t_off = p["t_coupure"]
    Omega = np.zeros_like(t)
    h = np.zeros_like(t)
    i = np.zeros_like(t)

    # Phase 1 : alimentation active (0 <= t <= t_coupure)
    mask_on = t <= t_off
    t_on = t[mask_on]
    if alpha > 0:
        exp_on = np.exp(-t_on / tau)
        Omega[mask_on] = alpha * (1.0 - exp_on)
        h[mask_on] = (r / k_red) * alpha * (t_on + tau * (exp_on - 1.0))
        i[mask_on] = (V_eff - K_Phi * Omega[mask_on]) / R

    omega_0 = float(Omega[mask_on][-1]) if np.any(mask_on) else 0.0
    h_0 = float(h[mask_on][-1]) if np.any(mask_on) else 0.0

    # Phase 2 : circuit ouvert après coupure (t > t_coupure)
    mask_off = t > t_off
    dt = t[mask_off] - t_off
    decel = C_res / J_eq
    t_arret = omega_0 / decel if decel > 0 else 0.0

    dt_eff = np.minimum(dt, t_arret)
    Omega[mask_off] = np.maximum(0.0, omega_0 - decel * dt)
    h[mask_off] = h_0 + (r / k_red) * (omega_0 * dt_eff - 0.5 * decel * dt_eff**2)
    i[mask_off] = 0.0

    v = (r / k_red) * Omega

    return {
        "Omega": Omega,
        "v": v,
        "h": h,
        "i": i,
        "K_Phi": K_Phi,
        "tau": tau,
        "omega_0": omega_0,
        "h_at_8s": h_0,
        "h_final": float(h[-1]),
        "t_arret": t_arret,
        "C_res": C_res,
        "J_eq": J_eq,
    }


t = np.linspace(0, 11.0, 1100)
res = simuler_essai(params, t, ajuster_k_phi=False)

print(f"J_eq : {res['J_eq']:.6e} kg.m^2 | K*Phi effectif : {res['K_Phi']:.5f} N.m/A | tau : {res['tau']:.4f} s")
print(f"Vitesse moteur à t=8s : {res['omega_0']:.1f} rad/s ({res['omega_0']*60/(2*np.pi):.0f} tr/min)")
print(f"Vitesse linéaire à t=8s : {res['v'][np.argmin(np.abs(t - params['t_coupure']))]:.3f} m/s")
print(f"Hauteur à t=8s : {res['h_at_8s']*100:.1f} cm | Hauteur finale : {res['h_final']*100:.1f} cm")
print(f"Temps d'arrêt prédit : {res['t_arret']:.2f} s (mesuré : {params['dt_arret_cible']:.2f} s)")

fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), sharex=True)
fig.suptitle("Simulation MCC : montée (0-8 s) puis coupure circuit ouvert", fontsize=11.5)

axes[0, 0].plot(t, res["Omega"] * 60.0 / (2.0 * np.pi), color="tab:blue")
axes[0, 0].axvline(params["t_coupure"], color="k", linestyle="--", linewidth=1, label="Coupure")
axes[0, 0].set_ylabel("Ω(t) [tr/min]")
axes[0, 0].legend()

axes[0, 1].plot(t, res["v"], color="tab:green")
axes[0, 1].axvline(params["t_coupure"], color="k", linestyle="--", linewidth=1)
axes[0, 1].set_ylabel("v(t) [m/s]")

axes[1, 0].plot(t, res["h"] * 100.0, color="tab:orange")
axes[1, 0].axvline(params["t_coupure"], color="k", linestyle="--", linewidth=1)
axes[1, 0].set_ylabel("h(t) [cm]")

axes[1, 1].plot(t, res["i"], color="tab:red")
axes[1, 1].axvline(params["t_coupure"], color="k", linestyle="--", linewidth=1)
axes[1, 1].set_ylabel("i(t) [A]")

for ax in axes.flat:
    ax.grid(True, linestyle="--", alpha=0.5)
for ax in axes[1, :]:
    ax.set_xlabel("Temps t [s]")

plt.tight_layout()
plt.show()