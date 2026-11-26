"""
iyy_compare.py - which poles move when the pitch moment of inertia changes?

Companion to mode_contributions.py. Same file format (aeroelastic_eigenvalues.dat, two columns: real, imag,
continuous time, rad/s). Point it at the stability/ folders of the baseline and the I_yy-perturbed case.

Method: one-to-one matching of the upper-half-plane poles (scipy linear_sum_assignment) so two poles can never
claim the same partner, then rank the matched pairs by how far they moved.

Elasticity = (relative change in |lambda|) / (relative change in I_yy).
  A mode governed by pitch inertia alone (short period) has omega ~ I_yy^-0.5, so elasticity ~ -0.5.
  Near 0  : not sensitive to pitch inertia (wake / aero lag modes, lateral modes).
  Large   : structural mode that the moved masses happen to excite (check the frequency; short period is
            well below the first structural mode).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------
BASE_DIR = '/Users/icc25/sharpy_cases/LLTA/output/llta_9ms_aeroelastic_unclamped_num-evals-9000/stability'                    # baseline case, stability/ folder
NEW_DIR  = '/Users/icc25/sharpy_cases/LLTA/output/llta_9ms_aeroelastic_unclamped_split_payload_moved_extreme/stability'       # I_yy-perturbed case, stability/ folder
IYY_BASE, IYY_NEW = 0.1440, 0.3098   # kg m^2, from rigid_body_inertia.py on each case

RE_MIN = None    # only report poles with real part above this (1/s). Use None once both runs have the full
                   # spectrum (num_evals 9000); with a 400-mode window the cut-off edge gives false mismatches.
F_MAX_HZ = None    # optional upper limit on damped frequency (Hz) for the report and plots
N_LIST = 20        # rows printed
SAVE_FIG = 'iyy_compare.png'

# ---------------------------------------------------------------------------------------
def load_eigs(folder):
    ev = np.loadtxt(folder + '/aeroelastic_eigenvalues.dat')
    return ev[:, 0] + 1j*ev[:, 1]

def upper(eigs):
    """Indices of poles kept: upper half plane plus real poles, zero eigenvalues (integrators) removed."""
    return np.where((eigs.imag >= -1e-9) & (abs(eigs) > 1e-6))[0]

def fmt_c(z):
    return f"{z.real:9.3f} {z.imag:+9.3f}j"

eA, eB = load_eigs(BASE_DIR), load_eigs(NEW_DIR)
iA, iB = upper(eA), upper(eB)

# one-to-one matching on the complex plane
cost = abs(eA[iA][:, None] - eB[iB][None, :])
r, c = linear_sum_assignment(cost)
ia, ib = iA[r], iB[c]                     # matched mode indices (baseline, new)
lamA, lamB = eA[ia], eB[ib]

d = abs(lamB - lamA)
rel = d / abs(lamA)
dI = (IYY_NEW - IYY_BASE) / IYY_BASE
elast = ((abs(lamB) - abs(lamA)) / abs(lamA)) / dI

keep = np.ones(len(ia), bool)
if RE_MIN is not None:
    keep &= (lamA.real > RE_MIN) & (lamB.real > RE_MIN)
if F_MAX_HZ is not None:
    keep &= abs(lamA.imag)/(2*np.pi) < F_MAX_HZ

print(f"Baseline: {len(eA)} poles, new: {len(eB)} poles; matched {len(ia)} upper-half-plane poles one-to-one.")
print(f"I_yy change: {IYY_BASE} -> {IYY_NEW} kg m^2 ({dI:+.1%}).  Reporting {int(keep.sum())} poles"
      + (f" with Re > {RE_MIN}" if RE_MIN is not None else "") + ".")
order = np.where(keep)[0]
order = order[np.argsort(-rel[order])]

print(f"\nLargest movers (ranked by relative shift):")
print("  base#  new#   baseline lambda        new lambda             d(Re)    d(Im)    rel.shift  elasticity")
for k in order[:N_LIST]:
    print(f"  {ia[k]:4d}  {ib[k]:4d}  {fmt_c(lamA[k])}  {fmt_c(lamB[k])}  {lamB[k].real-lamA[k].real:+7.3f}  "
          f"{lamB[k].imag-lamA[k].imag:+7.3f}  {rel[k]:8.2%}  {elast[k]:+8.2f}")

low = [k for k in order if abs(lamA[k].imag) < 2*np.pi*5]     # below 5 Hz: where flight dynamics live
print("\nBelow 5 Hz (flight-dynamics range), ranked by relative shift:")
for k in low[:10]:
    print(f"  {ia[k]:4d}  {ib[k]:4d}  {fmt_c(lamA[k])}  ->  {fmt_c(lamB[k])}   rel.shift {rel[k]:.2%}  "
          f"elasticity {elast[k]:+.2f}")
print("\nCaution: in dense wake regions a one-to-one match can still pair neighbours; a shift of a few % there")
print("is not evidence. A real pitch-inertia mode moves by ~|elasticity| x change in I_yy, in one consistent")
print(f"direction (expect |lambda| down by roughly {0.5*dI:.1%} for the short period).")

# ---------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(14, 6))
big = keep & (rel > 0.01)
for ax, zoom in zip(axs, (False, True)):
    ax.scatter(lamA.real[keep], lamA.imag[keep]/(2*np.pi), s=8, color='0.7', label='baseline')
    for k in np.where(big)[0]:
        ax.annotate('', xy=(lamB[k].real, lamB[k].imag/(2*np.pi)), xytext=(lamA[k].real, lamA[k].imag/(2*np.pi)),
                    arrowprops=dict(arrowstyle='->', color='tab:red', lw=1.0))
    ax.scatter(lamB.real[big], lamB.imag[big]/(2*np.pi), s=14, color='tab:red', label='moved > 1% (new case)')
    ax.axhline(0, color='0.5', lw=0.8)
    ax.set_xlabel('Real part (1/s)'); ax.set_ylabel('Damped frequency (Hz)')
    if zoom:
        ax.set_ylim(-0.1, 5); ax.set_title('Zoom: 0-5 Hz (flight-dynamics range)')
        for k in low[:6]:
            ax.annotate(f"{ia[k]}", (lamA[k].real, lamA[k].imag/(2*np.pi)), xytext=(4, 4),
                        textcoords='offset points', fontsize=8)
    else:
        ax.set_title(f'Pole shifts, I_yy {dI:+.1%} (arrows: baseline -> new)')
        ax.legend(loc='upper left', fontsize=9)
plt.tight_layout()
if SAVE_FIG:
    fig.savefig(SAVE_FIG, dpi=150)

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.scatter(ia[keep], np.maximum(rel[keep], 1e-9), s=12, color='tab:blue')
ax.axhline(0.01, color='k', ls='--', lw=0.8)
ax.set_yscale('log'); ax.grid(alpha=0.3, which='both')
ax.set_xlabel('Baseline mode index (sorted by real part, least damped first)')
ax.set_ylabel('Relative shift |new - base| / |base|')
ax.set_title('Which poles respond to the pitch-inertia change')
plt.tight_layout()
if SAVE_FIG:
    fig.savefig(SAVE_FIG.replace('.png', '_index.png'), dpi=150)
plt.show()