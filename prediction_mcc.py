import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# 1. PARAMÈTRES DU PROTOTYPE
# =============================================================================
params = {
    # Paramètres électromécaniques
    "K_Phi": 0.0098,       # Constante de couple / FEM [N.m/A ou V.s/rad]
    "R": 5.5,              # Résistance totale d'induit [Ohm] (4.8 ou 5.5 selon essai)
    "V": 10.0,             # Tension d'alimentation [V]
    "delta_Vb": 0.2,       # Chute de tension aux balais [V] (0.4 ou 0.2 selon essai)

    # Paramètres mécaniques
    "m": 0.025,            # Masse suspendue [kg] (25 g)
    "g": 9.81,             # Gravité [m/s^2]
    "r": 0.0029,           # Rayon du tambour [m] (2.9 mm)
    "rapport": 3.0,        # Rapport de réduction n (Ω_moteur / Ω_tambour)
    "J_eq": 3.16e-05,      # Inertie totale équivalente ramenée au moteur [kg.m^2]
    "C_sec": 1.4e-02,     # Couple de frottement sec ramené au moteur [N.m]

    # Durée de simulation
    "t_fin": 10,          # Durée totale [s]
}


# =============================================================================
# 2. SIMULATION DE LA MONTÉE EN CHARGE
# =============================================================================
def simuler_mcc(p: dict) -> dict:
    n = p["rapport"]
    V_eff = max(0.0, p["V"] - p["delta_Vb"])
    J_eq = p["J_eq"]

    # Couples résistants ramenés à l'arbre moteur (Eq. 2.3 du rapport)
    C_ch = (p["m"] * p["g"] * p["r"]) / n
    C_res = C_ch + p["C_sec"]

    # Constante de temps électromécanique (tau) et vitesse limite (omega_inf)
    tau = (p["R"] * J_eq) / (p["K_Phi"]**2)
    omega_inf = max(0.0, (V_eff / p["K_Phi"]) - (p["R"] * C_res) / (p["K_Phi"]**2))

    # Évolution temporelle (régime transitoire -> régime permanent)
    t = np.linspace(0, p["t_fin"], 1000)
    exp_t = np.exp(-t / tau)

    Omega = omega_inf * (1.0 - exp_t)
    v = (p["r"] / n) * Omega
    h = (p["r"] / n) * omega_inf * (t + tau * (exp_t - 1.0))
    i = (V_eff - p["K_Phi"] * Omega) / p["R"]

    return {
        "t": t, "Omega": Omega, "v": v, "h": h, "i": i,
        "C_ch": C_ch, "C_res": C_res, "tau": tau, "omega_inf": omega_inf
    }


# =============================================================================
# 3. RÉSULTATS ET GRAPHIQUES
# =============================================================================
res = simuler_mcc(params)
t = res["t"]

print(f"Couple de charge C_ch     : {res['C_ch']:.2e} N.m")
print(f"Couple résistant total    : {res['C_res']:.2e} N.m")
print(f"Constante de temps tau    : {res['tau']*1000:.2f} ms")
print(f"Vitesse régime permanent  : {res['omega_inf']*60/(2*np.pi):.0f} tr/min ({res['omega_inf']:.1f} rad/s)")
print(f"Vitesse linéaire finale   : {res['v'][-1]:.2f} m/s")
print(f"Courant de démarrage      : {res['i'][0]:.2f} A -> Régime permanent : {res['i'][-1]:.3f} A")

fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), sharex=True)
fig.suptitle(f"Simulation MCC en charge (m = {params['m']*1000:.0f} g, KΦ = {params['K_Phi']} N.m/A)", fontsize=11.5)

axes[0, 0].plot(t, res["Omega"] * 60.0 / (2.0 * np.pi), color="tab:blue")
axes[0, 0].set_ylabel("Vitesse moteur Ω [tr/min]")

axes[0, 1].plot(t, res["v"], color="tab:green")
axes[0, 1].set_ylabel("Vitesse masse v [m/s]")

axes[1, 0].plot(t, res["h"] * 100.0, color="tab:orange")
axes[1, 0].set_ylabel("Hauteur h [cm]")

axes[1, 1].plot(t, res["i"], color="tab:red")
axes[1, 1].set_ylabel("Courant i [A]")

for ax in axes.flat:
    ax.grid(True, linestyle="--", alpha=0.5)
for ax in axes[1, :]:
    ax.set_xlabel("Temps t [s]")

plt.tight_layout()
plt.show()