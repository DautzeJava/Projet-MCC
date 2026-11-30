import struct
import numpy as np

# =============================================================================
# 1. PARAMÈTRES À ADAPTER
# =============================================================================
FICHIER_STL = "rotor_collecteur_v3.stl"  # Vérifie le nom exact dans ton dossier
UNITE_EN_MM = True                       # True si exporté en mm, False si en m

# Option A (recommandé) : masse pesée de la pièce imprimée [g] (None = utilise DENSITE_PLA)
MASSE_PIECE_G = None
DENSITE_PLA = 1240.0        # [kg/m^3] (1240 = PLA plein 100 % ; ~450-600 = 20 % infill)

# Tige centrale en fer / acier
DIAMETRE_TIGE_MM = 6.0      # [mm]
LONGUEUR_TIGE_MM = 120.0    # [mm] -> à ajuster à la longueur réelle de ta tige
DENSITE_FER = 7850.0        # [kg/m^3]


def lire_stl(chemin: str) -> np.ndarray:
    """Lit automatiquement un fichier STL binaire ou ASCII -> tableau (N_tri, 3, 3)."""
    with open(chemin, "rb") as f:
        raw = f.read()

    # 1) Test STL binaire valide : taille exacte = 84 + 50 * n_tri
    if len(raw) >= 84:
        n_tri = struct.unpack("<I", raw[80:84])[0]
        if n_tri > 0 and 84 + n_tri * 50 == len(raw):
            dt = np.dtype([
                ("normal", "<f4", (3,)),
                ("vertices", "<f4", (3, 3)),
                ("attr", "<u2"),
            ])
            mesh = np.frombuffer(raw[84:], dtype=dt)
            print(f"Format détecté : STL binaire ({n_tri} triangles)")
            return mesh["vertices"].astype(np.float64)

    # 2) Test STL ASCII (texte)
    text = raw.decode("latin-1", errors="ignore")
    vertices = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))

    if len(vertices) >= 3 and len(vertices) % 3 == 0:
        n_tri = len(vertices) // 3
        print(f"Format détecté : STL ASCII ({n_tri} triangles)")
        return np.array(vertices, dtype=np.float64).reshape(n_tri, 3, 3)

    # 3) Diagnostic si aucun des deux formats n'est reconnu
    raise ValueError(
        f"Format STL non reconnu ({len(raw)} octets). "
        f"Début du fichier : {raw[:100]!r}"
    )


def inertie_maillage(tris: np.ndarray, masse_kg: float | None = None, densite: float = 1240.0) -> dict:
    """Calcule volume, centre de masse et (Ixx, Iyy, Izz) autour du centre de masse."""
    ref = tris.mean(axis=(0, 1))
    t_rel = tris - ref
    v0, v1, v2 = t_rel[:, 0], t_rel[:, 1], t_rel[:, 2]

    vol_i = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    volume = float(np.sum(vol_i))
    if volume < 0:
        vol_i = -vol_i
        volume = -volume

    c_rel = np.sum(vol_i[:, None] * (v0 + v1 + v2) / 4.0, axis=0) / volume
    centroid = ref + c_rel

    t_cm = tris - centroid
    v0, v1, v2 = t_cm[:, 0], t_cm[:, 1], t_cm[:, 2]
    vol_i = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    if np.sum(vol_i) < 0:
        vol_i = -vol_i

    c_xx = np.sum(vol_i * (
        v0[:, 0]**2 + v1[:, 0]**2 + v2[:, 0]**2
        + v0[:, 0]*v1[:, 0] + v1[:, 0]*v2[:, 0] + v2[:, 0]*v0[:, 0]
    )) / 10.0
    c_yy = np.sum(vol_i * (
        v0[:, 1]**2 + v1[:, 1]**2 + v2[:, 1]**2
        + v0[:, 1]*v1[:, 1] + v1[:, 1]*v2[:, 1] + v2[:, 1]*v0[:, 1]
    )) / 10.0
    c_zz = np.sum(vol_i * (
        v0[:, 2]**2 + v1[:, 2]**2 + v2[:, 2]**2
        + v0[:, 2]*v1[:, 2] + v1[:, 2]*v2[:, 2] + v2[:, 2]*v0[:, 2]
    )) / 10.0

    if masse_kg is not None:
        rho_eff = masse_kg / volume
        masse = masse_kg
    else:
        rho_eff = densite
        masse = densite * volume

    return {
        "volume_cm3": volume * 1e6,
        "masse_g": masse * 1e3,
        "dims_mm": (tris.max(axis=(0, 1)) - tris.min(axis=(0, 1))) * 1e3,
        "Ixx": rho_eff * (c_yy + c_zz),
        "Iyy": rho_eff * (c_xx + c_zz),
        "Izz": rho_eff * (c_xx + c_yy),
    }


# -----------------------------------------------------------------------------
# EXÉCUTION
# -----------------------------------------------------------------------------
tris = lire_stl(FICHIER_STL)
if UNITE_EN_MM:
    tris *= 1e-3  # mm -> m

masse_kg = MASSE_PIECE_G * 1e-3 if MASSE_PIECE_G is not None else None
res = inertie_maillage(tris, masse_kg=masse_kg, densite=DENSITE_PLA)

R_tige = (DIAMETRE_TIGE_MM * 1e-3) / 2.0
L_tige = LONGUEUR_TIGE_MM * 1e-3
m_tige = DENSITE_FER * np.pi * (R_tige**2) * L_tige
J_tige = 0.5 * m_tige * (R_tige**2)

print("\n=== PIÈCE 3D (STL) ===")
print(f"Dimensions (X, Y, Z) : {res['dims_mm'][0]:.1f} x {res['dims_mm'][1]:.1f} x {res['dims_mm'][2]:.1f} mm")
print(f"Volume               : {res['volume_cm3']:.2f} cm^3")
print(f"Masse utilisée       : {res['masse_g']:.1f} g")
print(f"Ixx (autour de X)    : {res['Ixx']:.6e} kg.m^2")
print(f"Iyy (autour de Y)    : {res['Iyy']:.6e} kg.m^2")
print(f"Izz (autour de Z)    : {res['Izz']:.6e} kg.m^2")

print("\n=== TIGE CENTRALE EN FER (d = 6 mm) ===")
print(f"Masse tige ({LONGUEUR_TIGE_MM:.0f} mm) : {m_tige * 1e3:.1f} g")
print(f"J_tige (axe tige)    : {J_tige:.6e} kg.m^2")

print("\n=== TOTAL (PIÈCE + TIGE) SELON L'AXE DE ROTATION ===")
print(f"Si rotation autour de X : J = {res['Ixx'] + J_tige:.6e} kg.m^2")
print(f"Si rotation autour de Y : J = {res['Iyy'] + J_tige:.6e} kg.m^2")
print(f"Si rotation autour de Z : J = {res['Izz'] + J_tige:.6e} kg.m^2")