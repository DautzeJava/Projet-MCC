import struct
import numpy as np

# =============================================================================
# 1. PARAMÈTRES À ADAPTER
# =============================================================================
UNITE_EN_MM = True                       # True si exporté en mm, False si en m
AXE_ROTATION = "Z"                       # Axe de rotation commun aux pièces : "X", "Y" ou "Z"
RAPPORT_REDUCTION = 3.0                  # k_red = Omega_moteur / Omega_sortie

# --- 1) Fichier STL du PETIT PIGNON (côté entrée / vitesse moteur) ---
STL_PIGNON = "gear-12.stl"                        # Ex: "pignon_entree.stl" (None = ignoré -> 0)
MASSE_PIGNON_G = None                    # Masse pesée [g] (None = utilise DENSITE_PIGNON)
DENSITE_PIGNON = 700.0                   # [kg/m^3]

# --- 2) Fichier STL de la GRANDE ROUE (côté sortie -> divisé par k_red^2) ---
STL_ROUE = "gear-36.stl"                          # Ex: "grande_roue_sortie.stl" (None = ignoré -> 0)
MASSE_ROUE_G = None                      # Masse pesée [g] (None = utilise DENSITE_ROUE)
DENSITE_ROUE = 700.0                     # [kg/m^3]

# --- 3) Fichier STL du TAMBOUR (côté sortie -> divisé par k_red^2) ---
STL_TAMBOUR = "spool-5mm.stl"                       # Ex: "tambour.stl" (None = ignoré -> 0)
MASSE_TAMBOUR_G = None                   # Masse pesée d'un tambour [g] (None = utilise DENSITE_TAMBOUR)
DENSITE_TAMBOUR = 7850.0                 # [kg/m^3] (ex: 7850 métal, 700 PLA)
SECOND_TAMBOUR_IDENTIQUE_SUR_MOTEUR = False  # True si le même tambour est aussi sur l'axe moteur (x1)

# --- 4) Pièce métallique ~2 cm (valeur à 0 par défaut) ---
LONGUEUR_PIECE_METAL_MM = 20.0           # [mm] (repère ~2 cm)
INERTIE_PIECE_METAL_DIRECTE = 0.0        # [kg.m^2] (0 par défaut)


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
            print(f"[{chemin}] STL binaire ({n_tri} triangles)")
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
        print(f"[{chemin}] STL ASCII ({n_tri} triangles)")
        return np.array(vertices, dtype=np.float64).reshape(n_tri, 3, 3)

    raise ValueError(
        f"Format STL non reconnu pour '{chemin}' ({len(raw)} octets). "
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


def charger_inertie_stl(
    chemin: str | None,
    masse_g: float | None,
    densite: float,
    axe: str,
    unite_en_mm: bool,
) -> tuple[float, dict | None]:
    """Charge un STL optionnel et retourne (J_sur_axe, infos_completes)."""
    if not chemin:
        return 0.0, None
    tris = lire_stl(chemin)
    if unite_en_mm:
        tris = tris * 1e-3
    masse_kg = masse_g * 1e-3 if masse_g is not None else None
    infos = inertie_maillage(tris, masse_kg=masse_kg, densite=densite)
    cle_axe = {"X": "Ixx", "Y": "Iyy", "Z": "Izz"}[axe]
    return float(infos[cle_axe]), infos


# -----------------------------------------------------------------------------
# EXÉCUTION
# -----------------------------------------------------------------------------
axe = AXE_ROTATION.upper()
if axe not in {"X", "Y", "Z"}:
    raise ValueError("AXE_ROTATION doit être 'X', 'Y' ou 'Z'.")

J_pignon, info_pignon = charger_inertie_stl(
    STL_PIGNON, MASSE_PIGNON_G, DENSITE_PIGNON, axe, UNITE_EN_MM
)
J_roue, info_roue = charger_inertie_stl(
    STL_ROUE, MASSE_ROUE_G, DENSITE_ROUE, axe, UNITE_EN_MM
)
J_tambour, info_tambour = charger_inertie_stl(
    STL_TAMBOUR, MASSE_TAMBOUR_G, DENSITE_TAMBOUR, axe, UNITE_EN_MM
)

J_tambour_moteur = J_tambour if SECOND_TAMBOUR_IDENTIQUE_SUR_MOTEUR else 0.0
J_sortie_ramene = (J_roue + J_tambour) / (RAPPORT_REDUCTION**2)
J_metal = INERTIE_PIECE_METAL_DIRECTE
J_eq_3pieces = J_pignon + J_tambour_moteur + J_metal + J_sortie_ramene

print(f"\n=== RÉSUMÉ SUR L'AXE {axe} (k_red = {RAPPORT_REDUCTION}) ===")
for nom, j_val, inf in [
    ("Pignon (entrée, x1)", J_pignon, info_pignon),
    ("Grande roue (sortie)", J_roue, info_roue),
    ("Tambour (sortie)", J_tambour, info_tambour),
]:
    if inf is not None:
        print(
            f"{nom:22s} : J = {j_val:.6e} kg.m^2 | "
            f"m = {inf['masse_g']:.1f} g | V = {inf['volume_cm3']:.2f} cm^3"
        )
    else:
        print(f"{nom:22s} : non renseigné (0.0 kg.m^2)")

print(f"{'Tambour moteur (x1)':22s} : {J_tambour_moteur:.6e} kg.m^2")
print(f"{'Pièce métal (~20 mm)':22s} : {J_metal:.6e} kg.m^2")
print(f"{'Sortie ramenée (/k^2)':22s} : {J_sortie_ramene:.6e} kg.m^2")
print(f"{'J_eq (3 pièces + métal)':22s} : {J_eq_3pieces:.6e} kg.m^2")