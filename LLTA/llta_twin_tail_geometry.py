import numpy as np

# =====================================================================================
# TWIN-TAIL LLTA - SHARPy inputs
# Source: Voltitude ASWing run file LLTA_TT_v2.asw (full-size prototype), Dec 2026.
# Values are the .asw values unless tagged [ASSUMED] or [ISABELLA]. Frame: A frame, x aft, y starboard, z up,
# origin at node 0 (wing spar at the centreline). No scaling is applied.
#
# NOT FROM THE .asw
#  [ASSUMED] t_main, t_tail   section thickness (only used for the sectional rotational inertia)
#  [ASSUMED] ea, ga           axial and shear stiffness placeholders (same as the single tail model)
#  [ASSUMED] tube radius of pods and centre avionics beam: taken from the .asw 'radius' column (0.0325 m)
#  [ISABELLA] span_tail       total span of each tailplane = 0.49 m, straddling its boom (15 Dec 2026).
#                              The .asw only gives one side (0.24 m).
#  [ISABELLA] wing_incidence  +5 deg to the fuselage, from the .asw '+' twist line and airframe photos.
#  Stiffness: the .asw labels all stiffness values 'estimate'. EIcc = EInn in the file, so edgewise = flapwise.
#  Wing x offset along the outer panel (0.017 m at the tip in the .asw) is neglected: the model wing is unswept.
# =====================================================================================

g = 9.81

# AERO / WING
chord_main = 0.225                  # m
ea_main = 0.35                      # fraction of chord from the leading edge (Xax)
cg_offset_main = 0.02               # m, wing section CG aft of the elastic axis (Ccg)
wing_incidence_deg = 5.0            # deg, wing set at +5 deg to the fuselage (see header)

# wing planform from the .asw rows t = 8 (kink) and t = 16 (tip)
y_kink = 0.9525                     # m, flat inner panel semi-span = boom station
y_tip, z_tip = 1.85069, 0.198367    # m, projected tip position (.asw)
outer_len = float(np.hypot(y_tip - y_kink, z_tip))
semi_span = y_kink + outer_len                  # along the beam, one wing
span_main = 2 * semi_span                       # along the beam, both wings (generator halves it)
span_projected = 2 * y_tip                      # = Bref in the .asw (3.7 m)
lambda_main = outer_len / semi_span             # fraction of the beam length that has dihedral
lambda_dihedral = float(np.degrees(np.arctan2(z_tip, y_tip - y_kink)))    # deg (12.45)
t_main = 0.02                       # [ASSUMED] m

# TAILS (each of the two)
chord_tail = 0.104                  # m - measured during visit
ea_tail = 0.25
chord_fin = 0.104                   # m
ea_fin = 0.25
fin_height = 0.24                   # m, each fin
span_tail = 0.49                    # m, total span of each tailplane, centred on its boom [ISABELLA]
t_tail = 0.02                       # [ASSUMED] m

# BOOMS (two, at the wing kinks). The pods and centre avionics bay are lumped masses, not beams (as the single tail payload bay)
length_boom = 0.87                  # m, kink to tail
offset_boom_z = 0.0                 # m, boom lies in the wing plane (.asw z = 0)

# WING FLAPS: the four 'spoilerons', modelled as ordinary trailing-edge ailerons (same layout as the single tail llta_geometry.py)
section_len = 0.890                 # m, each section
spoileron_len = 0.445               # m, centred in its section
section_start = {'centre': 0.095,   # m along the wing beam from node 0 to the inboard end of the section
                 'outer': 0.985}
cs_frac = 0.25                      # fraction of wing chord the flap covers (PLACEHOLDER, as the single tail)

# STRUCTURE (N m^2) - .asw 'estimate' values, EIcc = EInn
ea = 1e7                            # [ASSUMED] placeholder
ga = 1e5                            # [ASSUMED] placeholder
gj = 20.87
eiy = 51.25                         # flapwise
eiz = 51.25                         # edgewise (.asw EInn)

gj_boom = 7.16
eiy_boom = 71.713
eiz_boom = 71.713

# MASS PER LENGTH (.asw N/m -> kg/m)
m_bar_main = 2.4 / g
j_spanwise_main = m_bar_main * ((chord_main**2) + (t_main**2)) / 12     # torsion
j_chordwise_main = m_bar_main * (t_main**2) / 12
j_normal_main = m_bar_main * (chord_main**2) / 12

m_bar_tail = 0.86 / g               # tailplanes and fins share one entry
j_spanwise_tail = m_bar_tail * ((chord_tail**2) + (t_tail**2)) / 12
j_chordwise_tail = m_bar_tail * (t_tail**2) / 12
j_normal_tail = m_bar_tail * (chord_tail**2) / 12

m_bar_boom = 0.6 / g
j_bar_boom = 1600 * ((np.pi / 32) * ((0.01414**4) - (0.01176**4)))      # spar tube J (as the single tail)

# BAY STRUCTURE. The former pod beams (0.41 m each) and centre avionics beam (0.5495 m) carried 0.725 N/m (.asw). As in the single tail
# (mass_pod_struct), that structure is kept as its own lump at the old beam centroid, with the inertia of a solid cylinder whose axis is
# the material y axis of the attachment node (the bay axis, x_A, is y_B at the wing nodes).

bay_radius = 0.0325  # m, .asw 'radius' column [ASSUMED]

def cylinder_inertia(mass, radius, length):
    """Diagonal [Ixx, Iyy, Izz] in the node material frame, axis along y_B."""
    i_trans = mass * (3 * radius**2 + length**2) / 12
    return np.array([i_trans, 0.5 * mass * radius**2, i_trans])

pod_len, avionics_len = 0.41, 0.4 + 0.1495
pod_struct_mass = (0.725 / g) * pod_len             # kg per pod
avionics_struct_mass = (0.725 / g) * avionics_len   # kg

assert np.isclose(j_spanwise_main, j_chordwise_main + j_normal_main), "wing j_x != j_y + j_z"
assert np.isclose(j_spanwise_tail, j_chordwise_tail + j_normal_tail), "tail j_x != j_y + j_z"

# POINT MASSES from the .asw 'Weight' block: (name, weight N, [x, y, z] in the A frame, m).
# The generator attaches each one to the nearest structural node. Zero-weight rows are left out.
# Bays are lumped masses offset from the structural node they hang on ('attach': 'root' = node 0, 'kink_right' / 'kink_left' = the
# wing-boom junction nodes). Masses without 'attach' go to the nearest node. 'inertia' is the diagonal [Ixx, Iyy, Izz] in kg m^2
# about the mass's own CG, in the material frame of the attachment node (as lumped_mass_inertia in the single tail). Omitted = zero.
_pm = [
    ('Motor right',          0.2,    (-0.41,      0.9525,   0.0), 'kink_right'),
    ('Motor left',           0.2,    (-0.41,     -0.9525,   0.0), 'kink_left'),
    ('Pod mass right',       5.6868, (-0.11,      0.9525,   0.0), 'kink_right'),
    ('Pod mass left',        5.6868, (-0.11,     -0.9525,   0.0), 'kink_left'),
    ('Centre avionics',      5.2942, (-0.1,       0.0,      0.0), 'root'),
    ('Pod structure right',  None,   (-0.205,     0.9525,   0.0), 'kink_right'),    # mass set below from the beam mass per length
    ('Pod structure left',   None,   (-0.205,    -0.9525,   0.0), 'kink_left'),
    ('Avionics structure',   None,   (-0.125,     0.0,      0.0), 'root'), 
    ('Wing tip mass right',  0.3,    (0.0104214,  1.81819,  0.198852)),
    ('Wing tip mass left',   0.3,    (0.0104214, -1.81819,  0.198852)),
    ('Inner wing mass right', 0.2,   (0.0,        0.445,    0.0)),
    ('Inner wing mass left', 0.2,    (0.0,       -0.445,    0.0)),
    ('Boom end mass right',  0.5,    (0.87,       0.9525,   0.0)),
    ('Boom end mass left',   0.5,    (0.87,      -0.9525,   0.0)),
]
_pm = [e if len(e) == 4 else e + (None,) for e in _pm]
_struct = {'Pod structure right': (pod_struct_mass, pod_len), 'Pod structure left': (pod_struct_mass, pod_len),'Avionics structure': (avionics_struct_mass, avionics_len)}
lumped_mass_list = []
for n, w, p, a in _pm:
    if n in _struct:
        ms, L = _struct[n]
        lumped_mass_list.append(dict(name=n, mass=ms, pos=np.array(p, dtype=float), attach=a, inertia=cylinder_inertia(ms, bay_radius, L)))
    else:
        lumped_mass_list.append(dict(name=n, mass=w / g, pos=np.array(p, dtype=float), attach=a, inertia=np.zeros(3)))
motors = [i for i, p in enumerate(lumped_mass_list) if p['name'].startswith('Motor')]    # thrust acts at these

aircraft_mass = 3.152          # kg, sum of every .asw weight and beam (30.92 N). Voltitude quote 3.2 kg.
                                # The model is heavier by the extra tailplane span (0.49 m each against 0.24 m in the .asw).