import math

G = 9.81  # accélération de la pesanteur [m/s^2]

N = 250.0         # nombre de spires de l'induit
P_POLES = 1.0     # nombre de paires de pôles
D_BRANCHES = 1.0  # nombre de paires de dérivations (branches en parallèle)
PHI = 0.0098   # flux magnétique utile sous un pôle [Wb]
R = 4.7          # résistance totale Ra + Rd [ohm]
DVB = 0.6         # chute de tension aux balais [V]
J = 3.16e-05     # moment d'inertie du rotor + tambour [kg.m^2]
F = 0        # coefficient de frottement visqueux [N.m.s/rad] [Négligeable]
C_SEC = 3.36e-03  # couple de frottement sec [N.m]
RAYON = 0.0075   # rayon du tambour [m]

K = P_POLES * 2.0 * N / (D_BRANCHES * math.pi)  # constante du moteur k = p*Ns/(d*pi), Ns = 2N
DEN = R * F + (K * PHI) ** 2                    # dénominateur commun R*f + k^2*Phi^2


def alpha(V, m):
    """Vitesse angulaire en régime permanent [rad/s] pour une tension V [V] et une masse m [kg]."""
    return (K * PHI * (V - DVB) - R * (m * G * RAYON + C_SEC)) / DEN

def constante_temps(m):
    """Constante de temps C [s] de la réponse en vitesse pour une masse m [kg]."""
    return R * (J + m * RAYON ** 2) / DEN

def hauteur(T, V, m):
    """Hauteur [m] atteinte après un temps T [s] sous une tension V [V] avec une masse m [kg]."""
    C = constante_temps(m)
    return RAYON * alpha(V, m) * (T + C * (math.exp(-T / C) - 1.0))

def tension_minimale(m):
    """Tension minimale [V] en dessous de laquelle la charge de masse m [kg] ne bouge pas (alpha = 0)."""
    return DVB + R * (m * G * RAYON + C_SEC) / (K * PHI)

def temps_de_levage(m_g, h, V):
    """Temps [s] pour lever une charge de m_g [g] sur une hauteur h [m] sous une tension V [V] ; inf si elle ne peut pas monter."""
    m = m_g / 1000.0
    if alpha(V, m) <= 0:
        return math.inf
    lo, hi = 0.0, 1.0
    while hauteur(hi, V, m) < h:  # on agrandit la borne haute jusqu'à encadrer h
        hi *= 2.0
        if hi > 1e6:
            return math.inf
    for i in range(100):  # on répète l'opération pour trouver t indirectement en l'encadrant par calcul 
        mid = 0.5 * (lo + hi)
        if hauteur(mid, V, m) < h:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def tension_necessaire(m_g, h, T):
    """Tension [V] nécessaire pour lever une charge de m_g [g] sur une hauteur h [m] en un temps T [s] (inversion exacte de h(T))."""
    m = m_g / 1000.0
    C = constante_temps(m)
    alpha_req = h / (RAYON * (T + C * (math.exp(-T / C) - 1.0)))
    return DVB + (alpha_req * DEN + R * (m * G * RAYON + C_SEC)) / (K * PHI)



h_cible = 0.5
for m_g in (25, 50, 75, 100):
    v_min = tension_minimale(m_g / 1000)
    temps = [temps_de_levage(m_g, h_cible, V) for V in (6, 9, 12)]
    print(f"m = {m_g} g | V_min = {v_min:.2f} V | " f"T(6 V) = {temps[0]:.2f} s | T(9 V) = {temps[1]:.2f} s | T(12 V) = {temps[2]:.2f} s")

V_req = tension_necessaire(50, 0.5, 5.0)
print(f"Tension nécessaire pour 50 g, 0.5 m en 5 s : {V_req:.2f} V")
print(f"Temps de levage avec cette tension : {temps_de_levage(50, 0.5, V_req):.3f} s")