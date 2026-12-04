import numpy as np
import matplotlib.pyplot as plt

# --- 1. Paramètres du moteur (Tableau 3.1) ---
R = 4.8          # Résistance totale (Ohm)
K_phi = 0.0098   # Constante électromécanique (V.s/rad)
dVb = 0.2        # Chute de tension aux balais (V)
J = 3.16e-5      # Moment d'inertie total (kg.m^2)
C_sec = 3.36e-3  # Couple de frottement sec (N.m) (Peut varier)
n = 3            # Rapport de réduction
r = 0.02         # Rayon du tambour en m (à adapter)
g = 9.81         # Pesanteur (m/s^2)

# --- 2. Entrées utilisateur ---
m = float(input("Masse de la charge (en g) : ")) / 1000
h = float(input("Hauteur de levage (en m) : "))
T = float(input("Temps de levage (en s) : "))

# --- 3. Calcul de la tension V (Eq. 2.13 inversée) ---
C_ch = (m * g * r) / n
J_eq = J + (m * r**2) / (n**2)

terme_temps = T + (R * J_eq / K_phi**2) * (np.exp(-T * K_phi**2 / (R * J_eq)) - 1)
V = dVb + (R * (C_ch + C_sec)) / K_phi + (n * h * K_phi) / (r * terme_temps)

print(f"\nTension nécessaire : V = {V:.2f} V")

# --- 4. Graphique de la hauteur h(t) (Eq. 2.13 directe) ---
t = np.linspace(0, T, 200)
h_t = (r / n) * ((V - dVb) / K_phi - (R * (C_ch + C_sec)) / K_phi**2) * (
    t + (R * J_eq / K_phi**2) * (np.exp(-t * K_phi**2 / (R * J_eq)) - 1)
)

plt.plot(t, h_t, label=f"h(t) pour V = {V:.2f} V")
plt.scatter([T], [h], color="red", zorder=5, label=f"Cible ({T} s, {h} m)")
plt.title(f"Levage de {m*1000:.0f} g sur {h} m en {T} s")
plt.xlabel("Temps t (s)")
plt.ylabel("Hauteur h(t) (m)")
plt.grid(True)
plt.legend()
plt.show()