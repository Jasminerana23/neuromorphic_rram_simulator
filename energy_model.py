import numpy as np

# ---- Network shape (sklearn digits). For MNIST use (784,128) as first layer. ----
LAYERS = [(64, 128), (128, 64), (64, 10)]
N_COLS = sum(c for r, c in LAYERS)          # ADC conversions per inference
N_CELLS = 2 * sum(r * c for r, c in LAYERS) # devices read per inference (G+ and G-)

# ---- ASSUMED parameters. Replace with sourced values before reporting. ----
V_READ = 0.1      # V  (Padovani et al., IEEE EDL 2018; Zeinati et al., ECS 2022)
T_READ = 1e-3     # s  (same sources)
G_AVG  = 100e-6   # S  ASSUMED nominal; replace with mean G from the weight mapping
E_CELL_READ = G_AVG * V_READ**2 * T_READ            
E_ADC_UNIT  = 1e-14   # J per ADC conversion, x 2^bits [ASSUMED]

def energy_fixed(L):
    bits = int(np.log2(L))
    return N_CELLS * E_CELL_READ + N_COLS * E_ADC_UNIT * 2 ** bits

def energy_adaptive(f_easy, f_med, f_hard):
    # Controller always runs the 64-level pass first, then re-runs for escalated samples
    e64, e128, e256 = energy_fixed(64), energy_fixed(128), energy_fixed(256)
    return e64 + f_med * e128 + f_hard * e256

# Tier fractions from the MNIST test run (9660 easy, 212 medium, 128 hard of 10000)
f_easy, f_med, f_hard = 9660/10000, 212/10000, 128/10000

def report(cell_scale=1.0, adc_scale=1.0):
    global E_CELL_READ, E_ADC_UNIT
    old = E_CELL_READ, E_ADC_UNIT
    E_CELL_READ *= cell_scale
    E_ADC_UNIT *= adc_scale
    e = {L: energy_fixed(L) for L in (64, 128, 256)}
    ea = energy_adaptive(f_easy, f_med, f_hard)
    saving = 1 - ea / e[256]
    E_CELL_READ, E_ADC_UNIT = old
    return e, ea, saving

print("=" * 70)
print("ENERGY MODEL (ASSUMED PARAMETERS, per inference, joules)")
print(f"Devices read per inference: {N_CELLS}   ADC conversions: {N_COLS}")
e, ea, s = report()
for L in (64, 128, 256):
    print(f"  Fixed {L:3d}: {e[L]:.3e} J   ({e[L]/e[256]*100:5.1f}% of fixed-256)")
print(f"  Adaptive  : {ea:.3e} J   ({ea/e[256]*100:5.1f}% of fixed-256)")
print("=" * 70)

print("SENSITIVITY: adaptive saving vs fixed-256 when assumptions change")
print(f"{'cell x':>8} {'adc x':>8} {'saving':>10}")
for cs in (0.5, 1.0, 2.0):
    for ad in (0.5, 1.0, 2.0):
        _, _, sv = report(cs, ad)
        print(f"{cs:8.1f} {ad:8.1f} {sv*100:9.1f}%")
print("=" * 70)
print("=" * 70)
print("COMPARISON: ADAPTIVE vs FIXED-64 (the fair baseline, similar accuracy)")
e64 = energy_fixed(64)
ea_base = energy_adaptive(f_easy, f_med, f_hard)
print(f"  Fixed 64 energy  : {e64:.3e} J")
print(f"  Adaptive energy  : {ea_base:.3e} J")
print(f"  Adaptive vs Fixed-64: {(ea_base/e64 - 1)*100:+.1f}%")
print("=" * 70)

print("SENSITIVITY: adaptive vs fixed-64 when assumptions change")
print(f"{'cell x':>8} {'adc x':>8} {'adaptive vs fixed-64':>22}")
for cs in (0.5, 1.0, 2.0):
    for ad in (0.5, 1.0, 2.0):
        old = E_CELL_READ, E_ADC_UNIT
        E_CELL_READ *= cs
        E_ADC_UNIT *= ad
        d = energy_adaptive(f_easy, f_med, f_hard) / energy_fixed(64) - 1
        E_CELL_READ, E_ADC_UNIT = old
        print(f"{cs:8.1f} {ad:8.1f} {d*100:21.1f}%")
print("=" * 70)
# ---- Level-dependent conductance from trained weights (seed 0) ----
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

G_MIN = 1 / 100e3
G_MAX = 1 / 1e3

def _softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def _forward(X, W, b):
    acts, zs = [X], []
    a = X
    for i in range(3):
        z = a @ W[i] + b[i]
        zs.append(z)
        a = np.maximum(0, z) if i < 2 else _softmax(z)
        acts.append(a)
    return acts, zs

def _train(X_tr, y_tr, W, b, epochs=50, lr=0.1, batch=32):
    Ys = np.eye(10)[y_tr]
    for ep in range(epochs):
        idx = np.random.permutation(len(X_tr))
        for s in range(0, len(X_tr), batch):
            bi = idx[s:s+batch]
            xb, yb = X_tr[bi], Ys[bi]
            acts, zs = _forward(xb, W, b)
            n = len(bi)
            delta = (acts[-1] - yb) / n
            for i in reversed(range(3)):
                dW = acts[i].T @ delta
                db = delta.sum(axis=0)
                if i > 0:
                    delta = (delta @ W[i].T) * (zs[i-1] > 0)
                W[i] -= lr * dW
                b[i] -= lr * db

def _map_layer(W, L):
    Wmax = np.abs(W).max()
    kp = np.round(np.maximum(W, 0) / Wmax * (L - 1))
    kn = np.round(np.maximum(-W, 0) / Wmax * (L - 1))
    Gp = G_MIN + (G_MAX - G_MIN) * kp / (L - 1)
    Gn = G_MIN + (G_MAX - G_MIN) * kn / (L - 1)
    return Gp, Gn

X_all, y_all = load_digits(return_X_y=True)
X_all = X_all / 16.0
np.random.seed(0)
X_tr, _, y_tr, _ = train_test_split(X_all, y_all, test_size=0.2, random_state=0, stratify=y_all)
X_tr, _, y_tr, _ = train_test_split(X_tr, y_tr, test_size=0.2, random_state=0, stratify=y_tr)
sizes = [64, 128, 64, 10]
W_list = [np.random.randn(sizes[i], sizes[i+1]) * np.sqrt(2.0 / sizes[i]) for i in range(3)]
b_list = [np.zeros(sizes[i+1]) for i in range(3)]
_train(X_tr, y_tr, W_list, b_list)

def mean_G(L):
    vals = []
    for w in W_list:
        Gp, Gn = _map_layer(w, L)
        vals.append(Gp.ravel())
        vals.append(Gn.ravel())
    return np.concatenate(vals).mean()

print("=" * 70)
print("MAPPED MEAN CONDUCTANCE per level (seed 0 trained weights)")
G_L = {}
for L in (64, 128, 256):
    G_L[L] = mean_G(L)
    print(f"  L={L:3d}: mean G = {G_L[L]*1e6:8.2f} uS")
print("=" * 70)

# Level-dependent cell energy: E_cell(L) = N_CELLS * G_mean(L) * V^2 * tau
V_READ, T_READ = 0.1, 1e-3
def energy_fixed_ld(L):
    cell = N_CELLS * G_L[L] * V_READ**2 * T_READ
    adc = N_COLS * E_ADC_UNIT * 2 ** int(np.log2(L))
    return cell + adc

e_ld = {L: energy_fixed_ld(L) for L in (64, 128, 256)}
f_m, f_h = 212/10000, 128/10000
e_adapt = e_ld[64] + f_m * e_ld[128] + f_h * e_ld[256]

print("LEVEL-DEPENDENT ENERGY (per inference, J)")
for L in (64, 128, 256):
    print(f"  Fixed {L:3d}: {e_ld[L]:.4e} J")
print(f"  Adaptive  : {e_adapt:.4e} J")
print(f"  Adaptive vs Fixed-64 : {(e_adapt/e_ld[64]-1)*100:+.1f}%")
print(f"  Adaptive vs Fixed-256: {(e_adapt/e_ld[256]-1)*100:+.1f}%")
print("=" * 70)