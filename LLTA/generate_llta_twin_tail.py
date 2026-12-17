#! /usr/bin/env python3
import h5py as h5
import numpy as np
import os
import sharpy.utils.algebra as algebra
import llta_twin_tail_geometry as twin
import math
import sharpy.sharpy_main 
import argparse

# TWIN-TAIL LLTA PROTOTYPE. Derived from generate_llta_trim.py (LLTA, 1/3 scale, single boom).
# Geometry/mass/stiffness come from llta_twin_tail_geometry.py - see the GAP REGISTER at the top of that file.
# Topology: wing (R/L, with dihedral) + centre pod at node 0 + TWO tail booms attached at the dihedral kinks,
#           each boom carrying a fin/rudder and a tailplane/elevator centred on the boom.
case_name = 'llta_llta_twin_tail'
route = os.path.dirname(os.path.realpath(__file__)) + '/'

#Added for doing a u_inf sweep (but trim position might be different???)
#parser = argparse.ArgumentParser()
#parser.add_argument('--case_name', type=str, required=True)
#parser.add_argument('--velocity', type=float, required=True)
#args = parser.parse_args()

#case_name = args.case_name
#u_inf = args.velocity

# EXECUTION
"""Original Flow"""
'''flow = ['BeamLoader',
        'AerogridLoader',
        'AerogridPlot',         # Output of aero grid
        'BeamPlot',             # Beam structure and output data for static
        #'NonLinearStatic',
        #'StaticUvlm',
        # 'StaticTrim',           # Longitudinal static trim
        'StaticCoupled',       # Static coupled solver with GECM and UVLM. This needs calling when running DynamicCoupled (ref dynamiccoupled.py solver script)
        'LiftDistribution',
        'BeamLoads',            # Computation of beam loads and strains for static
        #'DynamicCoupled'       # Uses BeamLoads, BeamPlot and AerogridPlot at each timestep
        'Modal',                # Remember - this runs 1 step of dynamic coupled solver!
        #'LinearAssember',
        #'AsymptoticStability',
        'SaveData',             # This will capture .dat files for Mass, Stiffness and Damping matrices
        'AeroForcesCalculator'
        ]'''

# Static trim and structural modes
flow = ['BeamLoader',
        'AerogridLoader',
        'StaticCoupled',
        'StaticTrim',
        'Modal', # For getting CG position
        'BeamPlot',
        'AerogridPlot',
        'AeroForcesCalculator',
        'SaveData',
        ]

# Aerodynamic damping and aeroelastic modes
'''flow = ['BeamLoader',
        'AerogridLoader',
        'StaticCoupled',
        'StaticTrim',
        'DynamicCoupled',
        'Modal', # For getting CG position
        'LinearAssembler',
        'AsymptoticStability',
        'BeamPlot',
        'AerogridPlot',
        'AeroForcesCalculator',
        'SaveData',
        ]'''

# if free_flight is False, the motion of the centre of the wing is prescribed.
free_flight = True #This is clamp on/off
if not free_flight:
    case_name += '_prescribed'
    amplitude = 0 * np.pi / 180
    period = 3
    case_name += '_amp_' + str(amplitude).replace('.', '') + '_period_' + str(period)

# FLIGHT CONDITIONS
# the simulation is set such that the aircraft flies at a u_inf velocity while
# the air is calm.
u_inf = 9                                 # Freestream velocity (SI units) [GAP-8] 6.5 m/s x sqrt(3) Froude-scaled LLTA cruise speed
#Note: u_inf commented while doing run sweep of velocities
rho = 1.225                                              # Density (SI units) - 400ft flight test is 1.231 kg/m3 density. Sea level 1.225. 10km 0.4137

# trim sigma = 1.5                                      # What is this?
alpha = 0 #twin.alpha_deg * np.pi / 180                    # Angle of attack (rad)
beta = 0 # Side slip angle                              # Side slip angle (rad)
roll = 0 # Wings level                                  # Initial/static roll angle (rad) - wings level
gravity = True

'''### TO DO ###
#  Control surfaces - each is defined independently but left wing properties are copied from right (flexop), indicies will be offset for left wing based on right wing
# Airlerons - as from flexop_model
num_ailerons = 
ycoord_airlerons = 

# Elevators - as from flexop_model
numb_elevators = 
y_coord_elevators = 
'''

cs_deflection = 0 #-3 * np.pi / 180 #-2.08 * np.pi / 180                  # [NEEDS WORK] Control surface delfection (degrees to radians)
rudder_static_deflection = 0.0                          # Needed?
rudder_step = 0.0 * np.pi / 180                         # Needed? Step input to rudder (fin-tail coupling?)
thrust = 0.5 # initial guess only (N PER MOTOR). Trim solves for the real value. Applied at the two pod motor nodes
sigma = 1                                               # Stiffness scaling factor. Previously 1.5
lambda_dihedral = twin.lambda_dihedral * np.pi / 180    # Dihedral angle (rad) [GAP-10]
#alpha_zero_lift = twin.zero_alpha * np.pi / 180         # Zero alpha - NOT USED, called directly from llta_geometry.py

'''"Not needed for trim"
# gust settings
gust_intensity = 0.4 
gust_length = 0.5 * u_inf
gust_offset = 0.5 * u_inf'''

# numerics
n_step = 5                              # Changed Ramp up force applied over defined step count (previously 1)
structural_relaxation_factor = 0.6      # Changed Used in Static coupled solver settings (previously 0.3)
relaxation_factor = 0.35                # Changed Used in Dynamic coupled solver settings (previously 0.2)
tolerance = 1e-6
fsi_tolerance = 1e-4                    # More lenient convergence threshold than the default (1e-5)

num_cores = 2

# MODEL GEOMETRY
# aero
chord_main = twin.chord_main 
chord_tail = twin.chord_tail
chord_fin = twin.chord_fin 
reference_area = twin.chord_main * twin.span_projected # .asw convention: chord x projected span (Sref 0.83, Bref 3.7)
b_ref = twin.span_projected
c_ref = twin.chord_main
wing_incidence = np.deg2rad(twin.wing_incidence_deg) # aero twist of the wing panels (rad). Sign checked in the aero grid, see TWIST_SIGN
TWIST_SIGN = -1.0                                    # SHARPy aero twist is positive nose DOWN (checked in the aero grid: TE above LE for +twist), so -1 gives +5 deg nose-up incidence

dclda_wing = 4.97
cl_max_wing = 1.34
cl_min_wing = -1
aoa_l0_deg_wing = -6.2 # Sign convention??

dclda_tail = 6.18
cl_max_tail = 0.7
cl_min_tail = -0.7
aoa_l0_deg_tail = 0

dclda_fin = 6.18
cl_max_fin = 0.7
cl_min_fin = -0.7
aoa_l0_deg_fin = 0

# beam
span_main = twin.span_main / 2  # Semi-span
lambda_main = twin.lambda_main
ea_main = twin.ea_main #* chord_main  ????       # [OPEN - IS THIS SET CORRECTLY?] Position of elastic axis (as % of chord?) 

ea = twin.ea                            # Axial stiffness
ga = twin.ga                            # Shear stiffness
gj = twin.gj                            # Torsional stiffness
eiy = twin.eiy                          # Bending stiffness around the flapwise diration
eiz = twin.eiz                          # Bending stiffness around the edgewise direction

m_bar_main = twin.m_bar_main
# j_bar_main = twin.j_bar_main   # Baseline value before updates (introduced j_spanwise_main, j_chordwise_main, j_normal_main       
cg_offset_main = twin.cg_offset_main # Added during investigation of mass matrix and missing coupling terms. This is the CG offset from the elastic axis (+ve aft of EA)
print("Offset of CG from elastic axis for main wing is:", cg_offset_main)

# Twin tail booms (the single LLTA fuselage becomes two identical booms, one at each wing dihedral kink)
length_boom = twin.length_boom
offset_boom = twin.offset_boom_z          # Vertical offset of the boom end from the wing plane [GAP-11] - currently 0
sigma_boom = 1.4                          # (unused) Scaling factor on top of sigma for boom stiffness
m_bar_boom = twin.m_bar_boom
j_bar_boom = twin.j_bar_boom # Boom tube J, scaled from the LLTA spar tube

span_tail = twin.span_tail / 2              # Half span of EACH tailplane (each tailplane is centred on its boom)
ea_tail = twin.ea_tail
fin_height = twin.fin_height
ea_fin = twin.ea_fin
sigma_tail = 1                          # Scaling factor on top of sigma for fuselage stiffness - Voltitude assume same across board
m_bar_tail = twin.m_bar_tail
#j_bar_tail = 1600 * ((np.pi / 32) * ((0.01414**4)-(0.01176**4))) # SPAR J -> material density * (pi/32)*(OD^4-ID^4) rotational inertia per unit length (all three rotational DOFs), was carried over from generate_hale -> 0.08 (not correct) 

# lumped masses - the .asw point masses, each attached to the nearest structural node (done in generate_fem)
lumped_mass_list = twin.lumped_mass_list
n_lumped_mass = len(lumped_mass_list)
lumped_mass_nodes = np.zeros((n_lumped_mass,), dtype=int)
lumped_mass = np.zeros((n_lumped_mass,))
lumped_mass_position = np.zeros((n_lumped_mass, 3))     # Offset from the node, material FoR
lumped_mass_x_A = np.zeros((n_lumped_mass,))            # A-frame x of each mass, for report_mass_and_cg()
lumped_mass_inertia = np.zeros((n_lumped_mass, 3, 3))

# DISCRETISATION
# spatial discretisation
# chordiwse panels
m = 4 #changed from 4
# spanwise elements
n_elem_multiplier = 2
n_elem_main = int(4 * n_elem_multiplier)
n_elem_tail = int(2 * n_elem_multiplier)
n_elem_fin = int(2 * n_elem_multiplier)
n_elem_boom = int(2 * n_elem_multiplier)
n_surfaces = 8      # R wing, L wing, then per boom (starboard, port): fin, tailplane +y, tailplane -y

# temporal discretisation
physical_time = 20 #30
tstep_factor = 1 #0.75 #From line below, this is the only variable that makes sense to change, was 1.
dt = chord_main / (m * u_inf * tstep_factor)  # Updated so timestep is shedding of one chord length into wake
n_tstep = 1 #round(physical_time / dt) # set to 1 for Horton example. Need a single time step to give structure the velocity required for linearisation of rigid body equations to be correct

# Wake length: aftmost lifting-surface trailing edge + 2 spans.
# Convergence check (Oct 2026): induced-angle error < 0.015 deg at wing and tail.
WAKE_SPANS_BEYOND_AFT = 2

x_wing_te   = (1 - ea_main) * chord_main                    # wing TE aft of spar
x_aft_te    = length_boom + (1 - ea_tail) * chord_tail  # tail/fin TE
wake_length = (x_aft_te - x_wing_te) + WAKE_SPANS_BEYOND_AFT * twin.span_main
mstar = int(np.ceil(wake_length / (u_inf * dt)))            # u_inf*dt = wake panel length
print(f"Wake: {wake_length:.2f} m -> mstar = {mstar}")

# END OF INPUT-----------------------------------------------------------------

# beam processing
n_node_elem = 3
span_main1 = (1.0 - lambda_main) * span_main # inner section of 1 wing
print("Inner wing section length (m):", span_main1)
span_main2 = lambda_main * span_main # outer section of 1 wing
print("Outer wing section length (m):", span_main2)

n_elem_main1 = round(n_elem_main * (1 - lambda_main))
n_elem_main2 = n_elem_main - n_elem_main1
#print("Number of elements for span main 1:", n_elem_main1)
#print("Number of elements for span main 2:", n_elem_main2)

# total number of elements: wing (R+L) + 2 x (boom + fin + 2 tailplane halves)
n_booms = 2
n_elem = 0
n_elem += n_elem_main1 + n_elem_main1
n_elem += n_elem_main2 + n_elem_main2
n_elem += n_booms * (n_elem_boom + n_elem_fin + n_elem_tail + n_elem_tail)
print("Total elements:", n_elem)

# number of nodes per part
n_node_main1 = n_elem_main1 * (n_node_elem - 1) + 1
#print("Number of nodes for main_elem 1 (inner right wing)", n_node_main1)
n_node_main2 = n_elem_main2 * (n_node_elem - 1) + 1
n_node_main = n_node_main1 + n_node_main2 - 1
n_node_boom = n_elem_boom * (n_node_elem - 1) + 1
#print("This is the number of nodes for the fuselage",n_node_boom)
n_node_fin = n_elem_fin * (n_node_elem - 1) + 1
n_node_tail = n_elem_tail * (n_node_elem - 1) + 1

# total number of nodes
n_node = 0
n_node += n_node_main1 + n_node_main1 - 1
n_node += n_node_main2 - 1 + n_node_main2 - 1
n_node += n_booms * ((n_node_boom - 1) + (n_node_fin - 1) + (n_node_tail - 1) + (n_node_tail - 1))
print("The total number of nodes is:", n_node)
assert n_node == 2 * n_elem + 1, "node count != 2*n_elem + 1 (tree of 3-node elements)"

# Wing nodes where the booms attach (the dihedral kink of each wing: end node of the last inner-wing element)  [GAP-1]
# Right wing nodes: 0 ... n_node_main-1.  Left wing nodes start at n_node_main (node 0 is shared at the root).
kink_node_right = n_node_main1 - 1
kink_node_left = n_node_main + n_node_main1 - 2
y_boom = span_main1                     # Spanwise station of the booms = inner (flat) wing semi-span, since booms are at the kink [GAP-1]

# stiffness and mass matrices
n_stiffness = 4
base_stiffness_main = sigma * np.diag([ea, ga, ga, gj, eiy, eiz])
#base_stiffness_boom = base_stiffness_main.copy() * sigma_boom
base_stiffness_boom = np.diag([ea, ga, ga, twin.gj_boom, twin.eiy_boom, twin.eiz_boom])
base_stiffness_tail = base_stiffness_main.copy() * sigma_tail # EIy and EIz both come from the .asw (EIcc = EInn); no copying between them

n_mass = 4
# This was the original (and only line) -> base_mass_main = np.diag([m_bar_main, m_bar_main, m_bar_main, j_bar_main, 0.5 * j_bar_main, 0.5 * j_bar_main])

base_mass_main_right = np.diag([m_bar_main, m_bar_main, m_bar_main, twin.j_spanwise_main, twin.j_chordwise_main, twin.j_normal_main])
base_mass_main_right[2, 3] = -m_bar_main * cg_offset_main   # trans_z / torsion coupling (vertical translation - twist)
base_mass_main_right[3, 2] = -m_bar_main * cg_offset_main   # symmetric (matrix must be symmetric)
base_mass_main_right[0, 5] = m_bar_main * cg_offset_main
base_mass_main_right[5, 0] = m_bar_main * cg_offset_main

# Parallel axis theorem on inertia terms because j_XXX_main is just the wing's polar moment of inertia about it's own centroid.
# Mass matrix rotational block needs to be the inertia about the reference/elastic axis. Given the ccg_offset, this needs to be updated.
base_mass_main_right[3, 3] = twin.j_spanwise_main + m_bar_main * cg_offset_main**2      # torsion inertia, parallel-axis corrected
base_mass_main_right[5, 5] = twin.j_normal_main + m_bar_main * cg_offset_main**2  # edgewise inertia, parallel-axis corrected
print("Main right wing diagonal mass matrix", base_mass_main_right)

base_mass_main_left = np.diag([m_bar_main, m_bar_main, m_bar_main, twin.j_spanwise_main, twin.j_chordwise_main, twin.j_normal_main]) 
base_mass_main_left[2, 3] =  m_bar_main * cg_offset_main   # trans_z / torsion coupling (vertical translation - twist)
base_mass_main_left[3, 2] =  m_bar_main * cg_offset_main   # symmetric (matrix must be symmetric)
base_mass_main_left[0, 5] = -m_bar_main * cg_offset_main
base_mass_main_left[5, 0] = -m_bar_main * cg_offset_main

# Parallel axis theorem on inertia terms because j_XXX_main is just the wing's polar moment of inertia about it's own centroid.
# Mass matrix rotational block needs to be the inertia about the reference/elastic axis. Given the ccg_offset, this needs to be updated.
base_mass_main_left[3, 3] = twin.j_spanwise_main + m_bar_main * cg_offset_main**2      # torsion inertia, parallel-axis corrected
base_mass_main_left[5, 5] = twin.j_normal_main + m_bar_main * cg_offset_main**2        # edgewise inertia, parallel-axis corrected
print("Main left wing diagonal mass matrix", base_mass_main_left)

base_mass_boom = np.diag([m_bar_boom,
                              m_bar_boom,
                              m_bar_boom,
                              j_bar_boom,
                              j_bar_boom * 0.5,
                              j_bar_boom * 0.5])
print("Fuselage diagonal mass matrix", base_mass_boom)

base_mass_tail = np.diag([m_bar_tail,
                          m_bar_tail,
                          m_bar_tail,
                          twin.j_spanwise_tail, #j_bar_tail,
                          twin.j_chordwise_tail, #j_bar_tail * 0.5,
                          twin.j_normal_tail,]) #j_bar_tail * 0.5])
print("Tail diagonal mass matrix", base_mass_tail) # NOTE: Used for tail and fin. Assumed that CG is on elastic axis. No tail/fin CG from ASWing file

# PLACEHOLDERS
# beam
x = np.zeros((n_node,))
y = np.zeros((n_node,))
z = np.zeros((n_node,))
beam_number = np.zeros((n_elem,), dtype=int)
frame_of_reference_delta = np.zeros((n_elem, n_node_elem, 3))
structural_twist = np.zeros((n_elem, 3))
conn = np.zeros((n_elem, n_node_elem), dtype=int)
stiffness = np.zeros((n_stiffness, 6, 6))
elem_stiffness = np.zeros((n_elem,), dtype=int)
mass = np.zeros((n_mass, 6, 6))
elem_mass = np.zeros((n_elem,), dtype=int)
boundary_conditions = np.zeros((n_node,), dtype=int)
app_forces = np.zeros((n_node, 6))
beam_registry = {}   # name -> {'elems': (first, last+1), 'nodes': global node ids incl. attachment node}; filled by generate_fem(), used by generate_aero_file()

# aero
airfoil_distribution = np.zeros((n_elem, n_node_elem), dtype=int)
surface_distribution = np.zeros((n_elem,), dtype=int) - 1
surface_m = np.zeros((n_surfaces,), dtype=int)
m_distribution = 'uniform'
aero_node = np.zeros((n_node,), dtype=bool)
twist = np.zeros((n_elem, n_node_elem))
sweep = np.zeros((n_elem, n_node_elem))
chord = np.zeros((n_elem, n_node_elem,))
elastic_axis = np.zeros((n_elem, n_node_elem,))
#polars = {}


# FUNCTIONS-------------------------------------------------------------
def clean_test_files():
    fem_file_name = route + '/' + case_name + '.fem.h5'
    if os.path.isfile(fem_file_name):
        os.remove(fem_file_name)

    dyn_file_name = route + '/' + case_name + '.dyn.h5'
    if os.path.isfile(dyn_file_name):
        os.remove(dyn_file_name)

    aero_file_name = route + '/' + case_name + '.aero.h5'
    if os.path.isfile(aero_file_name):
        os.remove(aero_file_name)

    solver_file_name = route + '/' + case_name + '.sharpy'
    if os.path.isfile(solver_file_name):
        os.remove(solver_file_name)

    flightcon_file_name = route + '/' + case_name + '.flightcon.txt'
    if os.path.isfile(flightcon_file_name):
        os.remove(flightcon_file_name)


def generate_dyn_file():
    global dt
    global n_tstep
    global route
    global case_name
    global num_elem
    global num_node_elem
    global num_node
    global amplitude
    global period
    global free_flight

    dynamic_forces_time = None
    with_dynamic_forces = False
    with_forced_vel = False
    if not free_flight:
        with_forced_vel = True

    if with_dynamic_forces:
        f1 = 100
        dynamic_forces = np.zeros((num_node, 6))
        app_node = [int(num_node_main - 1), int(num_node_main)]
        dynamic_forces[app_node, 2] = f1
        force_time = np.zeros((n_tstep,))
        limit = round(0.05 / dt)
        force_time[50:61] = 1

        dynamic_forces_time = np.zeros((n_tstep, num_node, 6))
        for it in range(n_tstep):
            dynamic_forces_time[it, :, :] = force_time[it] * dynamic_forces

    forced_for_vel = None
    if with_forced_vel:
        forced_for_vel = np.zeros((n_tstep, 6))
        forced_for_acc = np.zeros((n_tstep, 6))
        for it in range(n_tstep):
            # if dt*it < period:
            # forced_for_vel[it, 2] = 2*np.pi/period*amplitude*np.sin(2*np.pi*dt*it/period)
            # forced_for_acc[it, 2] = (2*np.pi/period)**2*amplitude*np.cos(2*np.pi*dt*it/period)

            forced_for_vel[it, 3] = 2 * np.pi / period * amplitude * np.sin(2 * np.pi * dt * it / period)
            forced_for_acc[it, 3] = (2 * np.pi / period) ** 2 * amplitude * np.cos(2 * np.pi * dt * it / period)

    if with_dynamic_forces or with_forced_vel:
        with h5.File(route + '/' + case_name + '.dyn.h5', 'a') as h5file:
            if with_dynamic_forces:
                h5file.create_dataset(
                    'dynamic_forces', data=dynamic_forces_time)
            if with_forced_vel:
                h5file.create_dataset(
                    'for_vel', data=forced_for_vel)
                h5file.create_dataset(
                    'for_acc', data=forced_for_acc)
            h5file.create_dataset(
                'num_steps', data=n_tstep)

def material_frame(e, i):
    """Rotation from the element material frame to the A frame (same construction as SHARPy and aircraft_checks.py).
    e = element, i = local node index (no structural twist in this model)."""
    p0, p1 = np.array([x[conn[e, 0]], y[conn[e, 0]], z[conn[e, 0]]]), np.array([x[conn[e, 1]], y[conn[e, 1]], z[conn[e, 1]]])
    t = (p1 - p0) / np.linalg.norm(p1 - p0)
    zb = np.cross(t, frame_of_reference_delta[e, i])
    zb /= np.linalg.norm(zb)
    yb = np.cross(zb, t)
    return np.column_stack([t, yb, zb])

def place_lumped_masses_and_thrust():
    """Attach every .asw point mass to the nearest node; the offset is stored in that node's material frame.
    Thrust acts forward (-x_A) at the nodes that carry the two motors; app_forces are in the material frame."""
    nodes_xyz = np.column_stack((x, y, z))
    thrust_nodes_found = []
    for k, pm in enumerate(lumped_mass_list):
        attach_nodes = {'root': 0, 'kink_right': kink_node_right, 'kink_left': kink_node_left}
        if pm['attach'] is not None:
            node = attach_nodes[pm['attach']]
        else:
            node = int(np.argmin(np.linalg.norm(nodes_xyz - pm['pos'], axis=1)))
        e, i = next((e, i) for e in range(n_elem) for i in range(n_node_elem) if conn[e, i] == node)   # first element with the node
        R = material_frame(e, i)
        lumped_mass_nodes[k] = node
        lumped_mass[k] = pm['mass']
        lumped_mass_position[k] = R.T @ (pm['pos'] - nodes_xyz[node])
        lumped_mass_inertia[k] = np.diag(pm['inertia'])
        lumped_mass_x_A[k] = pm['pos'][0]
        if k in twin.motors:
            thrust_nodes_found.append(node)
            app_forces[node, 0:3] = thrust * (R.T @ np.array([-1.0, 0.0, 0.0]))
    thrust_nodes.extend(thrust_nodes_found)
    print("Point masses attached to nodes:", lumped_mass_nodes)
    print("Thrust nodes:", thrust_nodes)


thrust_nodes = []

def generate_fem():
    stiffness[0, ...] = base_stiffness_main
    stiffness[1, ...] = base_stiffness_main
    stiffness[2, ...] = base_stiffness_boom
    stiffness[3, ...] = base_stiffness_tail

    mass[0, ...] = base_mass_main_right
    mass[1, ...] = base_mass_main_left
    mass[2, ...] = base_mass_boom
    mass[3, ...] = base_mass_tail

    we = 0
    wn = 0
    # inner right wing
    beam_number[we:we + n_elem_main1] = 0
    y[wn:wn + n_node_main1] = np.linspace(0.0, span_main1, n_node_main1)

    for ielem in range(n_elem_main1):
        conn[we + ielem, :] = ((np.ones((3,)) * (we + ielem) * (n_node_elem - 1)) +
                               [0, 2, 1])
        for inode in range(n_node_elem):
            frame_of_reference_delta[we + ielem, inode, :] = [-1.0, 0.0, 0.0]

    #print("Connectivies array for inner RIGHT wing)", conn)
    elem_stiffness[we:we + n_elem_main1] = 0
    elem_mass[we:we + n_elem_main1] = 0
    boundary_conditions[0] = 1
    we += n_elem_main1
    wn += n_node_main1

    # outer right wing
    beam_number[we:we + n_elem_main2] = 0
    y[wn:wn + n_node_main2 - 1] = y[wn - 1] + np.linspace(0.0, np.cos(lambda_dihedral) * span_main2, n_node_main2)[1:]
    z[wn:wn + n_node_main2 - 1] = z[wn - 1] + np.linspace(0.0, np.sin(lambda_dihedral) * span_main2, n_node_main2)[1:]
    for ielem in range(n_elem_main2):
        conn[we + ielem, :] = ((np.ones((3,)) * (we + ielem) * (n_node_elem - 1)) +
                               [0, 2, 1])
        for inode in range(n_node_elem):
            frame_of_reference_delta[we + ielem, inode, :] = [-1.0, 0.0, 0.0]
    
    #print("Connectivities array added to show outer RIGHT wing)",conn)
    elem_stiffness[we:we + n_elem_main2] = 0
    elem_mass[we:we + n_elem_main2] = 0
    boundary_conditions[wn + n_node_main2 - 2] = -1
    we += n_elem_main2
    wn += n_node_main2 - 1

    # inner left wing
    beam_number[we:we + n_elem_main1] = 1
    y[wn:wn + n_node_main1 - 1] = np.linspace(0.0, -span_main1, n_node_main1)[1:]
    for ielem in range(n_elem_main1):
        conn[we + ielem, :] = ((np.ones((3,)) * (we + ielem) * (n_node_elem - 1)) +
                               [0, 2, 1])
        for inode in range(n_node_elem):
            frame_of_reference_delta[we + ielem, inode, :] = [1.0, 0.0, 0.0]
    conn[we, 0] = 0
    
    #print("Connectivities array added to show inner LEFT wing)",conn)
    elem_stiffness[we:we + n_elem_main1] = 1
    elem_mass[we:we + n_elem_main1] = 1
    we += n_elem_main1
    wn += n_node_main1 - 1

    # outer left wing
    beam_number[we:we + n_elem_main2] = 1
    y[wn:wn + n_node_main2 - 1] = y[wn - 1] + np.linspace(0.0, -np.cos(lambda_dihedral) * span_main2, n_node_main2)[1:]
    z[wn:wn + n_node_main2 - 1] = z[wn - 1] + np.linspace(0.0, np.sin(lambda_dihedral) * span_main2, n_node_main2)[1:]
    for ielem in range(n_elem_main2):
        conn[we + ielem, :] = ((np.ones((3,)) * (we + ielem) * (n_node_elem - 1)) +
                               [0, 2, 1])
        for inode in range(n_node_elem):
            frame_of_reference_delta[we + ielem, inode, :] = [1.0, 0.0, 0.0]
    
    #print("Connectivities array added to show outer LEFT wing)",conn)
    elem_stiffness[we:we + n_elem_main2] = 1
    elem_mass[we:we + n_elem_main2] = 1
    boundary_conditions[wn + n_node_main2 - 2] = -1
    we += n_elem_main2
    wn += n_node_main2 - 1

    # register the wing beams (used by generate_aero_file)
    beam_registry['wing_right'] = {'elems': (0, n_elem_main),
                                   'nodes': np.arange(0, n_node_main)}
    beam_registry['wing_left'] = {'elems': (n_elem_main, 2 * n_elem_main),
                                  'nodes': np.concatenate(([0], np.arange(n_node_main, n_node_main + n_node_main - 1)))}

    def register_beam(name, we_start, n_el, wn_start, n_new, attach_node):
        beam_registry[name] = {'elems': (we_start, we_start + n_el),
                               'nodes': np.concatenate(([attach_node], np.arange(wn_start, wn_start + n_new))).astype(int)}

    # TWIN BOOMS. Each boom group = boom + fin + tailplane (+y half) + tailplane (-y half).
    # Same construction conventions as the original single fuselage / fin / tail blocks (connectivity [0, 2, 1],
    # frame_of_reference_delta, first element of each beam patched onto the attachment node).
    # Beam numbers: 0/1 wings, then starboard boom group 2-5, port boom group 6-9.
    beam_id = 2
    for side, attach_node in [('stbd', kink_node_right), ('port', kink_node_left)]:
        y_pos = y[attach_node]      # spanwise station of this boom (= wing node it hangs off, +/- y_boom)
        x_pos = x[attach_node]
        z_pos = z[attach_node]

        # boom (replaces the LLTA fuselage)
        beam_number[we:we + n_elem_boom] = beam_id
        x[wn:wn + n_node_boom - 1] = x_pos + np.linspace(0.0, length_boom, n_node_boom)[1:]
        y[wn:wn + n_node_boom - 1] = y_pos
        z[wn:wn + n_node_boom - 1] = z_pos + np.linspace(0.0, offset_boom, n_node_boom)[1:]
        for ielem in range(n_elem_boom):
            conn[we + ielem, :] = ((np.ones((3,)) * (we + ielem) * (n_node_elem - 1)) +
                                   [0, 2, 1])
            for inode in range(n_node_elem):
                frame_of_reference_delta[we + ielem, inode, :] = [0.0, 1.0, 0.0]
        conn[we, 0] = attach_node   # boom root sits on the wing dihedral-kink node (computed from the discretisation, not hard-coded)
        elem_stiffness[we:we + n_elem_boom] = 2
        elem_mass[we:we + n_elem_boom] = 2
        register_beam(side + '_boom', we, n_elem_boom, wn, n_node_boom - 1, attach_node)
        we += n_elem_boom
        wn += n_node_boom - 1
        end_of_boom_node = wn - 1
        beam_id += 1

        # fin
        beam_number[we:we + n_elem_fin] = beam_id
        x[wn:wn + n_node_fin - 1] = x[end_of_boom_node]
        y[wn:wn + n_node_fin - 1] = y[end_of_boom_node]
        z[wn:wn + n_node_fin - 1] = z[end_of_boom_node] + np.linspace(0.0, fin_height, n_node_fin)[1:]
        for ielem in range(n_elem_fin):
            conn[we + ielem, :] = ((np.ones((3,)) * (we + ielem) * (n_node_elem - 1)) +
                                   [0, 2, 1])
            for inode in range(n_node_elem):
                frame_of_reference_delta[we + ielem, inode, :] = [-1.0, 0.0, 0.0]
        conn[we, 0] = end_of_boom_node
        elem_stiffness[we:we + n_elem_fin] = 3
        elem_mass[we:we + n_elem_fin] = 3
        register_beam(side + '_fin', we, n_elem_fin, wn, n_node_fin - 1, end_of_boom_node)
        we += n_elem_fin
        wn += n_node_fin - 1
        boundary_conditions[wn - 1] = -1     # fin tip is a free end
        beam_id += 1

        # tailplane, +y half
        beam_number[we:we + n_elem_tail] = beam_id
        x[wn:wn + n_node_tail - 1] = x[end_of_boom_node]
        y[wn:wn + n_node_tail - 1] = y[end_of_boom_node] + np.linspace(0.0, span_tail, n_node_tail)[1:]
        z[wn:wn + n_node_tail - 1] = z[end_of_boom_node]
        for ielem in range(n_elem_tail):
            conn[we + ielem, :] = ((np.ones((3,)) * (we + ielem) * (n_node_elem - 1)) +
                                   [0, 2, 1])
            for inode in range(n_node_elem):
                frame_of_reference_delta[we + ielem, inode, :] = [-1.0, 0.0, 0.0]
        conn[we, 0] = end_of_boom_node
        elem_stiffness[we:we + n_elem_tail] = 3
        elem_mass[we:we + n_elem_tail] = 3
        register_beam(side + '_tail_pos', we, n_elem_tail, wn, n_node_tail - 1, end_of_boom_node)
        we += n_elem_tail
        wn += n_node_tail - 1
        boundary_conditions[wn - 1] = -1     # tailplane tip is a free end
        beam_id += 1

        # tailplane, -y half
        beam_number[we:we + n_elem_tail] = beam_id
        x[wn:wn + n_node_tail - 1] = x[end_of_boom_node]
        y[wn:wn + n_node_tail - 1] = y[end_of_boom_node] - np.linspace(0.0, span_tail, n_node_tail)[1:]
        z[wn:wn + n_node_tail - 1] = z[end_of_boom_node]
        for ielem in range(n_elem_tail):
            conn[we + ielem, :] = ((np.ones((3,)) * (we + ielem) * (n_node_elem - 1)) +
                                   [0, 2, 1])
            for inode in range(n_node_elem):
                frame_of_reference_delta[we + ielem, inode, :] = [1.0, 0.0, 0.0]
        conn[we, 0] = end_of_boom_node
        elem_stiffness[we:we + n_elem_tail] = 3
        elem_mass[we:we + n_elem_tail] = 3
        register_beam(side + '_tail_neg', we, n_elem_tail, wn, n_node_tail - 1, end_of_boom_node)
        we += n_elem_tail
        wn += n_node_tail - 1
        boundary_conditions[wn - 1] = -1     # tailplane tip is a free end
        beam_id += 1

    assert we == n_elem and wn == n_node, "element/node bookkeeping mismatch: %d/%d elements, %d/%d nodes" % (we, n_elem, wn, n_node)

    place_lumped_masses_and_thrust()

    with h5.File(route + '/' + case_name + '.fem.h5', 'a') as h5file:
        coordinates = h5file.create_dataset(
            'coordinates', data=np.column_stack((x, y, z)))
        conectivities = h5file.create_dataset(
            'connectivities', data=conn)
        num_nodes_elem_handle = h5file.create_dataset(
            'num_node_elem', data=n_node_elem)
        num_nodes_handle = h5file.create_dataset(
            'num_node', data=n_node)
        num_elem_handle = h5file.create_dataset(
            'num_elem', data=n_elem)
        stiffness_db_handle = h5file.create_dataset(
            'stiffness_db', data=stiffness)
        stiffness_handle = h5file.create_dataset(
            'elem_stiffness', data=elem_stiffness)
        mass_db_handle = h5file.create_dataset(
            'mass_db', data=mass)
        mass_handle = h5file.create_dataset(
            'elem_mass', data=elem_mass)
        frame_of_reference_delta_handle = h5file.create_dataset(
            'frame_of_reference_delta', data=frame_of_reference_delta)
        structural_twist_handle = h5file.create_dataset(
            'structural_twist', data=structural_twist)
        bocos_handle = h5file.create_dataset(
            'boundary_conditions', data=boundary_conditions)
        beam_handle = h5file.create_dataset(
            'beam_number', data=beam_number)
        app_forces_handle = h5file.create_dataset(
            'app_forces', data=app_forces)
        lumped_mass_nodes_handle = h5file.create_dataset(
            'lumped_mass_nodes', data=lumped_mass_nodes)
        lumped_mass_handle = h5file.create_dataset(
            'lumped_mass', data=lumped_mass)
        lumped_mass_inertia_handle = h5file.create_dataset(
            'lumped_mass_inertia', data=lumped_mass_inertia)
        lumped_mass_position_handle = h5file.create_dataset(
            'lumped_mass_position', data=lumped_mass_position)


def report_mass_and_cg():
    """Mass and CG check (A frame: origin at node 0 / wing spar, x_A aft, y_A starboard, z_A up). Added for the twin-tail model:"""
    groups = {'wing': 0.0, 'boom (x2)': 0.0, 'tail+fin (x2 groups)': 0.0, 'lumped': 0.0}
    moment_x = 0.0
    for e in range(n_elem):
        n_start, n_end = conn[e, 0], conn[e, 1]
        length = np.linalg.norm(np.array([x[n_end], y[n_end], z[n_end]]) - np.array([x[n_start], y[n_start], z[n_start]]))
        m_e = mass[elem_mass[e], 0, 0] * length
        x_e = 0.5 * (x[n_start] + x[n_end])
        if elem_mass[e] in (0, 1):
            x_e += cg_offset_main           # wing section CG is cg_offset_main aft of the elastic axis
            groups['wing'] += m_e
        elif elem_mass[e] == 2:
            groups['boom (x2)'] += m_e
        else:
            groups['tail+fin (x2 groups)'] += m_e
        moment_x += m_e * x_e
    for i in range(n_lumped_mass):
        x_i = lumped_mass_x_A[i]
        groups['lumped'] += lumped_mass[i]
        moment_x += lumped_mass[i] * x_i
    total = sum(groups.values())
    x_cg = moment_x / total
    pct_mac = (x_cg + ea_main * chord_main) / chord_main * 100
    print("---- MASS / CG CHECK (full-scale twin-tail model) ----")
    for k, v in groups.items():
        print(f"  {k:24s}: {v:8.3f} kg")
    print(f"  {'TOTAL':24s}: {total:8.3f} kg   (.asw total: {twin.aircraft_mass:.3f} kg, difference {total - twin.aircraft_mass:+.3f} kg = wider tailplanes, 0.49 m against 0.24 m in the .asw)")
    print(f"  CG: x_A = {x_cg:+.4f} m aft of the wing spar  ->  {pct_mac:.1f} % MAC   (Voltitude flying range 35-43 % MAC)")
    return total, x_cg, pct_mac


def generate_aero_file():
    global x, y, z
    # control surfaces
    n_control_surfaces = 6      # 0 elevator, 1 rudder, 2-5 wing flaps (right centre, right outer, left centre, left outer)
    control_surface = np.zeros((n_elem, n_node_elem), dtype=int) - 1
    control_surface_type = np.zeros((n_control_surfaces,), dtype=int)
    control_surface_deflection = np.zeros((n_control_surfaces,))
    control_surface_chord = np.zeros((n_control_surfaces,), dtype=int)
    #control_surface_hinge_coord = np.zeros((n_control_surfaces,), dtype=float) # Not used by SHARPy 2.4

    # control surface type 0 = static
    # control surface type 1 = dynamic
    control_surface_type[0] = 0
    control_surface_deflection[0] = cs_deflection # Converted at input from degrees to radians
    control_surface_chord[0] = m # all-moving elevator: 100% chord, shared by BOTH tailplanes (m panels counted back from the trailing edge). SHARPy pivots it about its leading edge.
    #control_surface_hinge_coord[0] = -0.25  # nondimensional wrt elastic axis (+ towards the trailing edge)

    control_surface_type[1] = 0
    control_surface_deflection[1] = rudder_static_deflection
    control_surface_chord[1] = m # rudder: 100% chord, shared by BOTH tailplanes (m panels counted back from the trailing edge). SHARPy pivots it about its leading edge.
    #control_surface_hinge_coord[1] = -0.25  # nondimensional wrt elastic axis (+ towards the trailing edge)

    # Surfaces: 0 right wing, 1 left wing, then for each boom group (starboard, port): fin, tailplane +y, tailplane -y.
    # Element ranges and node ids come from beam_registry (filled in generate_fem) instead of hand-counted we/wn offsets.
    # right wing (surface 0, beam 0)
    i_surf = 0
    we, we_end = beam_registry['wing_right']['elems']
    airfoil_distribution[we:we_end, :] = 0
    surface_distribution[we:we_end] = i_surf
    surface_m[i_surf] = m
    aero_node[beam_registry['wing_right']['nodes']] = True
    temp_chord = np.linspace(chord_main, chord_main, n_node_main)
    temp_sweep = np.linspace(0.0, 0 * np.pi / 180, n_node_main)
    node_counter = 0
    for i_elem in range(we, we_end):
        for i_local_node in range(n_node_elem):
            if not i_local_node == 0:
                node_counter += 1
            chord[i_elem, i_local_node] = temp_chord[node_counter]
            elastic_axis[i_elem, i_local_node] = ea_main
            sweep[i_elem, i_local_node] = temp_sweep[node_counter]
            twist[i_elem, i_local_node] = TWIST_SIGN * wing_incidence      # wing incidence to the fuselage

    #polars[0] = build_polar_from_aswing(dclda_wing, cl_max_wing, cl_min_wing, aoa_l0_deg_wing,
                                        #cm0=0.0, cd0=0.015,
                                        #aoa_range_deg=(-45, 45), n_points=161)

    # left wing (surface 1, beam 1)
    i_surf = 1
    we, we_end = beam_registry['wing_left']['elems']
    airfoil_distribution[we:we_end, :] = 0
    surface_distribution[we:we_end] = i_surf
    surface_m[i_surf] = m
    aero_node[beam_registry['wing_left']['nodes']] = True
    temp_chord = np.linspace(chord_main, chord_main, n_node_main)
    node_counter = 0
    for i_elem in range(we, we_end):
        for i_local_node in range(n_node_elem):
            if not i_local_node == 0:
                node_counter += 1
            chord[i_elem, i_local_node] = temp_chord[node_counter]
            elastic_axis[i_elem, i_local_node] = ea_main
            sweep[i_elem, i_local_node] = -temp_sweep[node_counter]
            twist[i_elem, i_local_node] = TWIST_SIGN * wing_incidence      # wing incidence to the fuselage

    # WING FLAPS (the 'spoilerons', modelled as ailerons): four static surfaces, indices 2-5, one index each so they can
    # move independently. Each is a flap on the rear cs_frac of the chord, spanning spoileron_len centred in its section.
    # Positions are arc length along the wing beam from node 0, so the dihedral and the different inner/outer element
    # lengths are handled. A flap covers whole elements: those whose midpoint lies inside its span (at least one).
    n_panels_cs = int(round(twin.cs_frac * m))
    if n_panels_cs < 1:
        raise ValueError('cs_frac is smaller than one chordwise panel')
    flaps = [(2, 'wing_right', 'centre'), (3, 'wing_right', 'outer'), (4, 'wing_left', 'centre'), (5, 'wing_left', 'outer')]
    for idx, beam_name, sec in flaps:
        we, we_end = beam_registry[beam_name]['elems']
        seg = [np.linalg.norm(np.array([x[conn[e, 1]], y[conn[e, 1]], z[conn[e, 1]]]) -
                            np.array([x[conn[e, 0]], y[conn[e, 0]], z[conn[e, 0]]])) for e in range(we, we_end)]
        ends = np.cumsum(seg)
        mids = ends - 0.5 * np.array(seg)
        y0 = twin.section_start[sec] + (twin.section_len - twin.spoileron_len) / 2
        y1 = y0 + twin.spoileron_len
        chosen = [we + k for k in range(len(seg)) if y0 <= mids[k] < y1]
        if not chosen:
            chosen = [we + int(np.argmin(np.abs(mids - 0.5 * (y0 + y1))))]
        control_surface[chosen, :] = idx
        control_surface_type[idx] = 0                      # static
        control_surface_deflection[idx] = 0.0
        control_surface_chord[idx] = n_panels_cs           # hinge = front edge of the flap, x/c = 1 - n_panels_cs / m
        print('flap', idx, beam_name, sec, 'elements', chosen[0], 'to', chosen[-1], 'modelled span %.3f m' % sum(seg[e - we] for e in chosen),
            '(design %.3f m), chord %.0f%%' % (twin.spoileron_len, 100 * n_panels_cs / m))
    
    # Tail groups. Every elevator (tailplane) shares control surface 0 and every rudder (fin) shares control surface 1,
    # so the two elevators move together (symmetric, the trim variable) and the two rudders move together. 
    i_surf = 2
    for side in ['stbd', 'port']:
        # fin (airfoil 1)
        we, we_end = beam_registry[side + '_fin']['elems']
        airfoil_distribution[we:we_end, :] = 1
        surface_distribution[we:we_end] = i_surf
        surface_m[i_surf] = m
        aero_node[beam_registry[side + '_fin']['nodes']] = True
        for i_elem in range(we, we_end):
            for i_local_node in range(n_node_elem):
                chord[i_elem, i_local_node] = chord_fin
                elastic_axis[i_elem, i_local_node] = ea_fin
                control_surface[i_elem, i_local_node] = 1
        i_surf += 1

        # tailplane halves (airfoil 2): +y half then -y half
        for half in ['_tail_pos', '_tail_neg']:
            we, we_end = beam_registry[side + half]['elems']
            airfoil_distribution[we:we_end, :] = 2
            surface_distribution[we:we_end] = i_surf
            surface_m[i_surf] = m
            aero_node[beam_registry[side + half]['nodes']] = True
            for i_elem in range(we, we_end):
                for i_local_node in range(n_node_elem):
                    twist[i_elem, i_local_node] = -0
                    chord[i_elem, i_local_node] = chord_tail
                    elastic_axis[i_elem, i_local_node] = ea_tail
                    control_surface[i_elem, i_local_node] = 0
            i_surf += 1

    #polars[1] = build_polar_from_aswing(dclda_tail, cl_max_tail, cl_min_tail, aoa_l0_deg_tail,
                                        #cm0=0.0, cd0=0.015,
                                        #aoa_range_deg=(-45, 45), n_points=161)
    #polars[2] = build_polar_from_aswing(dclda_fin, cl_max_fin, cl_min_fin, aoa_l0_deg_fin,
                                        #cm0=0.0, cd0=0.015,
                                        #aoa_range_deg=(-45, 45), n_points=161)

    assert i_surf == n_surfaces, "surface count mismatch: %d built, n_surfaces = %d" % (i_surf, n_surfaces)

    n_airfoils = int(np.amax(airfoil_distribution)) + 1
    #assert set(polars.keys()) == set(range(n_airfoils)), (
    #    f"airfoil_distribution uses IDs 0..{n_airfoils - 1} but polars only has "
    #    f"entries for {sorted(polars.keys())} -- every ID needs a polar table, no gaps."
    #)

    #for k, v in polars.items():
    #    print(k, np.shape(v))
    
    with h5.File(route + '/' + case_name + '.aero.h5', 'a') as h5file:
        airfoils_group = h5file.create_group('airfoils')
        # add one airfoil
        naca_airfoil_main = airfoils_group.create_dataset('0', data=np.column_stack(
            generate_naca_camber(P=4, M=6))) # originally M=0 but LLTA airfoil is cambered. Zero-lift angle is -6.2 degrees, looking at M and P values -> set M = 6, P = 4 for wing. Leaving tail as is for now
        naca_airfoil_tail = airfoils_group.create_dataset('1', data=np.column_stack(
            generate_naca_camber(P=0, M=0)))
        naca_airfoil_fin = airfoils_group.create_dataset('2', data=np.column_stack(
            generate_naca_camber(P=0, M=0)))

        # chord
        chord_input = h5file.create_dataset('chord', data=chord)
        dim_attr = chord_input.attrs['units'] = 'm'

        # twist
        twist_input = h5file.create_dataset('twist', data=twist)
        dim_attr = twist_input.attrs['units'] = 'rad'

        # sweep
        sweep_input = h5file.create_dataset('sweep', data=sweep)
        dim_attr = sweep_input.attrs['units'] = 'rad'

        # airfoil distribution
        airfoil_distribution_input = h5file.create_dataset('airfoil_distribution', data=airfoil_distribution)

        surface_distribution_input = h5file.create_dataset('surface_distribution', data=surface_distribution)
        surface_m_input = h5file.create_dataset('surface_m', data=surface_m)
        m_distribution_input = h5file.create_dataset('m_distribution', data=m_distribution.encode('ascii', 'ignore'))

        aero_node_input = h5file.create_dataset('aero_node', data=aero_node)
        elastic_axis_input = h5file.create_dataset('elastic_axis', data=elastic_axis)

        control_surface_input = h5file.create_dataset('control_surface', data=control_surface)
        control_surface_deflection_input = h5file.create_dataset('control_surface_deflection',
                                                                 data=control_surface_deflection)
        control_surface_chord_input = h5file.create_dataset('control_surface_chord', data=control_surface_chord)
        #control_surface_hinge_coord_input = h5file.create_dataset('control_surface_hinge_coord',
        #                                                          data=control_surface_hinge_coord)
        control_surface_types_input = h5file.create_dataset('control_surface_type', data=control_surface_type)

        
        #for k, v in polars.items():
        #    arr = np.asarray(v)
        #    assert arr.ndim == 2 and arr.shape[1] == 4, (
        #        f"polars[{k}] has shape {arr.shape}, expected (n_points, 4) "
        #        f"[aoa_rad, cl, cd, cm] - did you forget to populate this airfoil?")
        
        #polars_group = h5file.create_group('polars')
        #for i_airfoil in range(n_airfoils):
        #    polars_group.create_dataset('{:g}'.format(i_airfoil), data=polars[i_airfoil])

def generate_naca_camber(M, P):
    mm = M * 1e-2
    p = P * 1e-1

    def naca(x, mm, p):
        if x < 1e-6:
            return 0.0
        elif x < p:
            return mm / (p * p) * (2 * p * x - x * x)
        elif x > p and x < 1 + 1e-6:
            return mm / ((1 - p) * (1 - p)) * (1 - 2 * p + 2 * p * x - x * x)

    x_vec = np.linspace(0, 1, 1000)
    y_vec = np.array([naca(x, mm, p) for x in x_vec])
    return x_vec, y_vec

def build_polar_from_aswing(dclda, cl_max, cl_min, aoa_l0_deg,
                             cm0=0.0, cd0=0.015,
                             aoa_range_deg=(-20, 20), n_points=161):
    """
    Builds a [aoa_rad, cl, cd, cm] table from ASWing's linear/clipped model:
    a straight CL = dCLda * (alpha - aoa_l0) line, hard-clipped at CLmax/CLmin
    -- this gives SHARPy a real stall ceiling, unlike UVLM's unbounded ~2pi
    growth on its own.

    dclda:    lift-curve slope, per radian (e.g. ASWing's DCLda)
    cl_max, cl_min: stall clip bounds
    aoa_l0_deg: zero-lift angle, degrees
    cm0:      constant moment coefficient -- ONLY valid if your 'Cm' is a
              single reference value, not alpha-dependent (see note below)
    cd0:      placeholder profile-drag coefficient -- NOT a fix for the
              missing-drag problem, just a stand-in until you have a real
              CD source (XFOIL etc.); do not use an induced-drag formula
              here, UVLM already computes induced drag on its own.
    """
    aoa_deg = np.linspace(aoa_range_deg[0], aoa_range_deg[1], n_points)
    aoa_rad = np.radians(aoa_deg)
    aoa_l0_rad = np.radians(aoa_l0_deg)

    cl_linear = dclda * (aoa_rad - aoa_l0_rad)
    cl = np.clip(cl_linear, cl_min, cl_max)

    cd = np.full_like(aoa_rad, cd0)
    cm = np.full_like(aoa_rad, cm0)

    return np.column_stack([aoa_rad, cl, cd, cm])

def generate_solver_file():
    file_name = route + '/' + case_name + '.sharpy'
    settings = dict()
    settings['SHARPy'] = {'case': case_name,
                          'route': route,
                          'flow': flow,
                          'write_screen': 'on',
                          'write_log': 'on',
                          'log_folder': route + '/output/',
                          'log_file': case_name + '.log'}

    settings['BeamLoader'] = {'unsteady': 'off', # was 'on', changed to 'off' in Horton example for asymptotic stability
                              'orientation': algebra.euler2quat(np.array([roll,
                                                                          alpha,
                                                                          beta]))} # Default is: [1.0, 0, 0, 0] 
    settings['AerogridLoader'] = {'unsteady': 'off', # was 'on', changed to 'off' in Horton example for asymptotic stability
                                  'aligned_grid': 'on',
                                  'mstar': mstar, #int(20 / tstep_factor), # set to int(ws.M * ws.Mstarfactor) in Horton example which is chordwise panels * multiplier (also 20)
                                  'freestream_dir': ['1', '0', '0'],
                                  # Horton example defines 'control_surface_deflection': [''], here. Why?
                                  'wake_shape_generator': 'StraightWake',
                                  'wake_shape_generator_input': {'u_inf': u_inf,
                                                                 'u_inf_direction': ['1', '0', '0'],
                                                                 'dt': dt}}

    settings['NonLinearStatic'] = {'print_info': 'off',
                                   'max_iterations': 150, # 200 in Horton example for asymptotic stability
                                   'num_load_steps': 1, 
                                   'delta_curved': 1e-1, # What is this setting?
                                   'min_delta': tolerance, 
                                   'gravity_on': gravity,
                                   'gravity': 9.81}

    settings['StaticUvlm'] = {'print_info': 'on',
                              'horseshoe': 'off', # This is default False
                              'num_cores': num_cores, # 4 in Horton example for asymptotic stability
                              'n_rollup': 0, # [TO DO] Settings state to use at least n_rollup > 1.1*m_star
                              'rollup_dt': dt,
                              'rollup_aic_refresh': 1,
                              'rollup_tolerance': 1e-4, 
                              'velocity_field_generator': 'SteadyVelocityField',
                              'velocity_field_input': {'u_inf': u_inf,
                                                       'u_inf_direction': [1., 0, 0]},
                              'rho': rho}

    settings['StaticCoupled'] = {'print_info': 'on',
                                 'structural_solver': 'NonLinearStatic',
                                 'structural_solver_settings': settings['NonLinearStatic'],
                                 'aero_solver': 'StaticUvlm',
                                 'aero_solver_settings': settings['StaticUvlm'],
                                 'max_iter': 100, # 200 in Horton example for asymptotic stability
                                 'n_load_steps': n_step, # 1 in Horton example for asymptotic stability
                                 'tolerance': fsi_tolerance,
                                 'relaxation_factor': structural_relaxation_factor,} # 0.2 in Horton example for asymptotic stability
                                 #'correct_forces_method': 'PolarCorrection',
                                 #'correct_forces_settings': {'cd_from_cl': 'off',
                                                             #'moment_from_polar': 'off',
                                                             #'correct_lift': 'on',
                                                             #'aoa_cl0': [], #twin.zero_alpha, # deg or rad?
                                                             #'skip_surfaces': [2, 3, 4],
                                                             #'write_induced_aoa': True}}

    settings['StaticTrim'] = {'print_info': 'on',
                              'solver': 'StaticCoupled',
                              'solver_settings': settings['StaticCoupled'],
                              'initial_alpha': alpha,
                              'initial_deflection': cs_deflection,
                              'initial_thrust': thrust,
                              'thrust_nodes': thrust_nodes,       # the two motors (at the kink nodes); 'thrust' is per motor
                              'save_info': True} # Horton example has additional settings defined:  'max_iter': 200, 'fz_tolerance': 1e-2, 'fx_tolerance': 1e-2,'m_tolerance': 1e-2}

    settings['NonLinearDynamicCoupledStep'] = {'print_info': 'off',
                                               'initial_velocity_direction': [-1., 0., 0.], # Horton example has this defined too
                                               'max_iterations': 950,
                                               'delta_curved': 1e-1, # 1e-6 from Horton example
                                               'min_delta': tolerance, 
                                               'newmark_damp': 5e-3,
                                               'gravity_on': gravity,
                                               'gravity': 9.81,
                                               'num_steps': n_tstep,
                                               'dt': dt,
                                               'initial_velocity': u_inf}

    settings['NonLinearDynamicPrescribedStep'] = {'print_info': 'off',
                                                  'max_iterations': 950,
                                                  'delta_curved': 1e-1,
                                                  'min_delta': tolerance,
                                                  'newmark_damp': 5e-3,
                                                  'gravity_on': gravity,
                                                  'gravity': 9.81,
                                                  'num_steps': n_tstep,
                                                  'dt': dt,
                                                  'initial_velocity': u_inf * int(free_flight)}

    
    #Solver settings for modal analysis - all settings delcared and set to defaults - [COMPARE AGAINST GENERATE_HALE_INTERIM]
    settings['Modal'] = {'print_info': True,
                         'rigid_body_modes': True, #generate_hale.py set to True
                         'use_undamped_modes': True,
                         'NumLambda': 30, #generate_hale.py set to 30, this doubles if use_undamped_modes is set to False
                         'write_modes_vtk': True,
                         'print_matrices': True,
                         'save_data': True,
                         'continuous_eigenvalues': False,
                         'dt': 0, #generate_hale.py set to dt # dt set to dt, not zero, in Horton example
                         #'delta_curved': 0.01, # Not defined in Horton example
                         'plot_eigenvalues': False, 
                         #'max_rotation_deg': 15.0, # Not defined in Horton example, what is the default?
                         #'max_displacement': 0.15, # Not defined in Horton example, what is the default?
                         #'use_custom_timestep': -1, # Not defined in Horton example, what is the default?
                         'rigid_modes_ppal_axes': True, # Not defined in Horton example, what is the default?
                         'rigid_modes_cg': False} # False in Horton example - NOTE: this is not implemented in SHARPy (according to modal.py comments)

    relative_motion = 'off'
    if not free_flight:
        relative_motion = 'on'
    settings['StepUvlm'] = {'print_info': 'on',
                            'num_cores': num_cores, # 4 in Horton example
                            'convection_scheme': 2, # set by 'wake_type' in Horton example
                            'gamma_dot_filtering': 3, # Was set at 6, changed to 3 in Horton example
                            'velocity_field_generator': 'SteadyVelocityField', # Was GustVelocityField, changed to Steady velocity field used in Horton example
                            'velocity_field_input': {'u_inf': u_inf*0, # Was u_inf previously, changed to match Horton example, previously int(not free_flight) * u_inf, 0 in Horton example
                                                     'u_inf_direction': [1., 0, 0],},
                                                     #'gust_shape': '1-cos', # Not used in Horton example
                                                     #'gust_parameters': {'gust_length': gust_length, # Not used in Horton example
                                                     #                   'gust_intensity': gust_intensity * u_inf},
                                                     #'offset': gust_offset,
                                                     #'relative_motion': relative_motion},
                            'rho': rho,
                            'n_time_steps': n_tstep,
                            'dt': dt}

    if free_flight:
        solver = 'NonLinearDynamicCoupledStep'
    else:
        solver = 'NonLinearDynamicPrescribedStep'
    settings['DynamicCoupled'] = {'structural_solver': solver,
                                  'structural_solver_settings': settings[solver],
                                  'aero_solver': 'StepUvlm',
                                  'aero_solver_settings': settings['StepUvlm'],
                                  'fsi_substeps': 200, #default is 200 - tried changing to divide into more steps before one aero step is done, didn't seem to work
                                  'fsi_tolerance': fsi_tolerance,
                                  'relaxation_factor': relaxation_factor,
                                  'minimum_steps': 1,
                                  'relaxation_steps': 150,
                                  #'structural_substeps': 4, #New setting declared as part of troubleshooting Singular Matrix (tip from Kelvin)
                                  'final_relaxation_factor': 0.5,
                                  'n_time_steps': n_tstep, # 1 for Horton example
                                  'dt': dt,
                                  'include_unsteady_force_contribution': 'off', # Was 'on', changed to 'off' to match Horton example
                                  'postprocessors': ['BeamLoads', 'BeamPlot', 'AerogridPlot', 'WriteVariablesTime'], #, 'PlotFlowField'],
                                  'postprocessors_settings': {'BeamLoads': {'csv_output': 'on'},
                                                              'BeamPlot': {'include_rbm': True,
                                                                           'include_applied_forces': 'on'},
                                                              'AerogridPlot': {
                                                                  'include_rbm': True,
                                                                  'include_applied_forces': 'on',
                                                                  'minus_m_star': 0},
                                                              #'PlotFlowField': {'velocity_field_input': u_inf}
                                                              'WriteVariablesTime' : {
                                                                'structure_nodes': 16, # Free-end node ID
                                                                'structure_variables': ['pos'],
                                                                  #'cleanup_old_solution': 'on',
                                                                  },
                                                              }}

    settings['BeamLoads'] = {'csv_output': 'off'}

    settings['BeamPlot'] = {'include_rbm': True,
                            'include_FoR': True,
                            'include_applied_forces': 'on'}


    settings['AerogridPlot'] = {'include_rbm': 'off', # Was True, changed to 'off' for Horton example 
                                #'include_forward_motion': 'off', # Not defined for Horton example, what is the default?
                                #'include_applied_forces': 'on', # Not defined for Horton example, what is the default?
                                'minus_m_star': 0, 
                                'u_inf': u_inf,
                                #'dt': dt,    # Not defined for Horton example, what is the default?
                                } 

    settings['LinearAssembler'] = {'linear_system': 'LinearAeroelastic',
                                   'linear_system_settings': {
                                       'beam_settings': {'modal_projection': True,
                                                         'inout_coords': 'modes', # was 'nodes', set to 'modes' in Horton example
                                                         'discrete_time': True,
                                                         'newmark_damp': 0.005, # was 0.05, set to 0.005 in Horton example
                                                         'discr_method': 'newmark',
                                                         'dt': dt,
                                                         'proj_modes': 'undamped',
                                                         #'use_euler': 'off', # Not set in beam setting in Horton example, set outside to 'on'
                                                         'num_modes': 30, # was 40, set to 9 in Horton example
                                                         'print_info': 'on',
                                                         'gravity': 'on',
                                                         'remove_dofs': []},
                                       'aero_settings': {'dt': dt,
                                                         'integr_order': 2,
                                                         'density': rho,
                                                         'remove_predictor': False,
                                                         'use_sparse': 'off', # Was True, set to 'off' in Horton example
                                                         'remove_inputs': ['u_gust']},
                                       'track_body': 'on', # Added setting in Horton example
                                       'use_euler': 'on', # Added setting in Horton example
                                   }}

    settings['AsymptoticStability'] = {'target_system': ['aeroelastic'],
                                       #'modes_to_plot': [], # Not set in Horton example, what is the default?
                                       #'display_root_locus': 'off', # Not set in Horton example, what is the default?
                                       'frequency_cutoff': 0,
                                       'export_eigenvalues': True, # Not set in Horton example, what is the default?
                                       'num_evals': 400,
                                       'print_info': True} # was 40, Set to 100 in Horton example
    
    settings['SaveData'] = {'save_aero': True}

    settings['LiftDistribution'] = {'rho': rho}

    settings['AeroForcesCalculator'] = {'write_text_file': True,
                                        'text_file_name': case_name + '_aeroforces.csv',
                                        'screen_output': True,
                                        'coefficients': True, #Was off, set to True for Horton example
                                        'S_ref': reference_area,
                                        'b_ref': b_ref,
                                        'c_ref': c_ref,
                                        'q_ref': 0.5 * rho * u_inf**2}
    
    #settings['PlotFlowField'] = {'velocity_field_input': u_inf}

    import configobj
    config = configobj.ConfigObj()
    config.filename = file_name
    for k, v in settings.items():
        config[k] = v
    config.write()

clean_test_files()
generate_fem()
report_mass_and_cg()
generate_aero_file()
generate_solver_file()
generate_dyn_file()

# Run Sharpy case - added to be able to run Sharpy case automatically and get data object
# Pull out raw data for displacement here to assess instead of visualising in Paraview
data = sharpy.sharpy_main.main(['', route + '/' + case_name + '.sharpy'])

"""Data Analysis [CLEAN UP]"""
#timestep_data = data.structure.timestep_info[-1]
#print(vars(timestep_data).keys())

#print("The steady applied forces are:", timestep_data.pos)

#print("Structure (timestep_info): ", data.structure.timestep_info)
#print("Structure (ini_info): ", data.structure.ini_info)
#print("Settings: ", dir(data.structure))
#print('All variables in data object:', vars(data))

'''def explore(obj, name='data', depth=0, max_depth=3):
    indent = '  ' * depth
    try:
        attrs = vars(obj).keys()
    except TypeError:
        print(f"{indent}{name} = {type(obj)}")
        return
    for attr in attrs:
        child = getattr(obj, attr)
        print(f"{indent}.{attr}  ({type(child).__name__})")
        if depth < max_depth and hasattr(child, '__dict__'):
            explore(child, attr, depth+1, max_depth)

explore(data)'''
'''
boundary_conditions = data.structure.boundary_conditions
print("Boundary conditions:", boundary_conditions)

# Inspect immediately after
stiffness_db = data.structure.stiffness_db
elem_stiffness = data.structure.elem_stiffness
print("Stiffness matrix:", stiffness_db)
print("Element stiffness assignments:", elem_stiffness)

"""mass_db = data.structure.mass_db
elem_mass = data.structure.elem_mass
print("Mass matrix:", mass_db)
print("Element mass assignments:", mass_db)

for i, K in enumerate(stiffness_db):
    print(f'Entry {i}: EI1={K[5,5]:.4e}, EI2={K[4,4]:.4e}, ratio={K[4,4]/K[5,5]:.4f}')

#for i, s in enumerate(elem_stiffness):
#    print(f'  Element {i}: stiffness entry {s}')

# Summary count
for entry in [0, 1, 2, 3]:
    count = np.sum(elem_stiffness == entry)
    print(f'Stiffness entry {entry} used by {count} elements')"""


#Static Trim Analysis (Equilibrium State)
# Displacement of each beam node at the last timestep
ts = data.structure.timestep_info[-1]
print(vars(ts).keys())  # see all available fields

print("Node deformed positions:", ts.pos)          # nodal positions (deformed), shape (n_nodes, 3), which is x,y,z for each node?
#print("Node velocities:", ts.pos_dot)      # nodal velocities
#print(ts.psi)          # CRV (Cartesian Rotation Vectors) at each element. Wing twist, references/coordinate systems compared. Standard 'output'. Think about how these can be compared with ASWing. 

pos_ini = data.structure.ini_info.pos
np.savetxt('pos_ini.txt', pos_ini)
print(pos_ini)'''