import hashlib, json, math, os, re, shutil, statistics, subprocess, time
from collections import deque
from datetime import datetime, timezone
import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import rustworkx as rx
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

BASE_DIR = "" #path of the py file
os.makedirs(BASE_DIR, exist_ok=True)
os.chdir(BASE_DIR)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans", "axes.labelweight": "bold", "axes.titleweight": "bold",
    "axes.linewidth": 2.2, "xtick.major.width": 2.2, "ytick.major.width": 2.2,
    "xtick.minor.width": 1.6, "ytick.minor.width": 1.6, "xtick.major.size": 6.5, "ytick.major.size": 6.5,
    "xtick.labelsize": 13.0, "ytick.labelsize": 13.0, "axes.labelsize": 14.5,
    "legend.fontsize": 10.5, "legend.framealpha": 0.96, "legend.edgecolor": "black",
})

# Main constants and protocol parameters
IBM_CHANNEL = os.getenv("IBM_CHANNEL", "ibm_quantum_platform")
IBM_BACKEND_NAME = "ibm_fez"
IBM_INSTANCE = os.getenv("IBM_INSTANCE", None)

LOCK_FILE, HISTORY_STATE_FILE = "locked_ibm_real_qpu_config.json", "rounds_history_ibm_real.json"
SP800_90B_BIN_PATH = "" #path of the nist sp800 test
HADAMARD_ROOT, BENCHMARK_ROOT = "Hadamard", "Benchmark"
AGG_HADAMARD_META_FILE = "aggregated_hadamard_metadata.txt"
AGG_BENCHMARK_META_FILE = "aggregated_benchmark_metadata.txt"
AGG_EXPERIMENT_META_FILE = "aggregated_experiment_metadata.txt"
AGG_XOR_ENTROPY_ERROR_FILE = os.path.join(BENCHMARK_ROOT, "aggregated_xor_entropy_vs_errors.txt")
AGG_STRATIFIED_TABLE_FILE = os.path.join(BENCHMARK_ROOT, "aggregated_stratified_health_table.txt")

NUM_ISOLATED_PAIRS, CIRCUIT_QUBITS = 8, 16
SHOTS_PER_RUN = None
TARGET_BYTES, MAX_ROUNDS = 1024 * 1024, 0 #increase max round to run the real code
CHAOS_A, CHAOS_B, CHAOS_C, CHAOS_D = 3.14, 2.71, 4.12, 3.58
EXPANSION_FACTOR, DECIMAL_SCALE = 4096, 10.0 ** 7
H_THRESHOLDS = [(0.0740, "HEALTHY"), (0.1520, "MODERATE"), (0.3219, "ELEVATED"), (0.4150, "DEGRADED")]


# For experiment: plot styling helpers
# Applies uniform formatting to figure axes and saves both PDF and PNG outputs.
def style_and_save(fig, base_path, tick_size=12.5, spine_width=2.1, pad_inches=0.18, leg_lw=1.5):
    for ax in fig.get_axes():
        for sp in ax.spines.values():
            sp.set_linewidth(spine_width)
        if tick_size is not None:
            ax.tick_params(axis="both", which="major", labelsize=tick_size, width=spine_width, length=6.5)
            ax.tick_params(axis="both", which="minor", labelsize=max(tick_size - 2.0, 11.0),
                           width=spine_width * 0.72, length=4.2)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontweight("bold")
        if (leg := ax.get_legend()) is not None:
            leg.get_frame().set_linewidth(leg_lw)
            for t in leg.get_texts():
                t.set_fontweight("bold")
    fig.savefig(f"{base_path}.pdf", dpi=300, bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(f"{base_path}.png", dpi=300, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)


# For experiment: places a bold, framed legend centered underneath the given axis.
def bottom_legend(ax, ncol=3, bbox_y=-0.22, fontsize=10.5, frame_lw=1.4):
    leg = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, bbox_y),
        ncol=ncol,
        prop={"size": fontsize, "weight": "bold"},
        frameon=True,
        edgecolor="black",
        facecolor="white",
    )
    leg.get_frame().set_linewidth(frame_lw)
    return leg


# Main: NIST SP 800-90B entropy evaluation and health tiering
# Locates an executable NIST SP 800-90B ea_non_iid binary if available.
def find_ea_bin():
    return next((p for p in (SP800_90B_BIN_PATH.strip(), shutil.which("ea_non_iid"), "./ea_non_iid")
                 if p and os.path.isfile(p) and os.access(p, os.X_OK)), None)


# Runs ea_non_iid on the XOR byte stream and falls back to an MCV estimate if unavailable.
def evaluate_sp800_90b_xor_file(xor_bin_path, xor_bytes):
    ea_bin = find_ea_bin()
    if ea_bin and len(xor_bytes) >= 1000:
        proc = subprocess.run([ea_bin, "-v", "-v", xor_bin_path, "8"], capture_output=True, text=True, timeout=300)
        out_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
        headers = [("MCV", "Most Common Value"), ("t-Tuple", "t-Tuple"), ("LRS", "LRS"),
                   ("MultiMCW", "MultiMCW Prediction"), ("Lag", "Lag Prediction"),
                   ("MultiMMC", "MultiMMC Prediction"), ("LZ78Y", "LZ78Y Prediction")]
        est = {}
        for lbl, hdr in headers:
            m = re.search(rf"Literal {re.escape(hdr)} Estimate\s*:\s*min entropy\s*=\s*([0-9.eE+-]+)", out_txt, re.I)
            if m and 0.0 <= (v := float(m.group(1))) <= 8.0 and not math.isnan(v):
                est[lbl] = round(v, 6)
        if est:
            best = max(est, key=est.get)
            h_max = float(est[best])
            return {"source": f"NIST-SP800-90B ({ea_bin})", "best_estimator": best, "max_entropy_8bit": h_max,
                    "normalized_max_entropy": h_max / 8.0, "estimators": est,
                    "normalized_estimators": {k: round(v / 8.0, 6) for k, v in est.items()}}
    arr = np.frombuffer(xor_bytes, dtype=np.uint8)
    n, p_max = int(arr.size), float(np.max(np.bincount(arr, minlength=256))) / max(int(arr.size), 1)
    p_u = min(1.0, p_max + 2.5758293035489004 * math.sqrt(max(p_max * (1.0 - p_max), 0.0) / max(n - 1, 1)))
    h_mcv = round(min(8.0, max(0.0, -math.log2(p_u) if p_u > 0.0 else 8.0)), 6)
    return {"source": "Python-Fallback-SP800-90B-NonIID", "best_estimator": "MCV", "max_entropy_8bit": h_mcv,
            "normalized_max_entropy": h_mcv / 8.0, "estimators": {"MCV": h_mcv},
            "normalized_estimators": {"MCV": round(h_mcv / 8.0, 6)}}


# Maps normalized 8-bit XOR min-entropy to a discrete QPU health status label.
def evaluate_xor_entropy_health(entropy_8bit):
    h = max(0.0, min(8.0, float(entropy_8bit)))
    h_norm = h / 8.0
    status = next((s for thr, s in H_THRESHOLDS if h_norm <= thr), "CRITICAL")
    return {"health_score": round(h_norm, 6), "status": status, "xor_entropy_8bit": round(h, 6),
            "xor_entropy_norm": round(h_norm, 6), "xor_entropy_status": status}


# Main: IBM backend initialization and qubit pair selection
# Formats a physical qubit index as a labeled name string.
def _qb_name(hw_obj, q_idx):
    return f"Q{q_idx}"


# Selects connected physical qubit pairs that are pairwise separated by a distance greater than one hop.
def _find_isolated_pairs(cmap_obj, num_needed):
    deg, edges = {}, set()
    for u, v in cmap_obj.get_edges():
        u, v = int(u), int(v)
        if u != v:
            deg[u], deg[v] = deg.get(u, 0) + 1, deg.get(v, 0) + 1
            edges.add((min(u, v), max(u, v)))
    iso = []
    for qc, qt in sorted(edges, key=lambda e: (deg[e[0]] + deg[e[1]], e[0], e[1])):
        if all(q1 != q2 and cmap_obj.distance(q1, q2) > 1 for sc, st in iso for q1 in (qc, qt) for q2 in (sc, st)):
            iso.append((qc, qt))
            if len(iso) >= num_needed:
                break
    return iso


# Connects to the IBM Quantum Runtime service, loads any existing lock file, and returns the target backend.
def init_real_ibm_backend():
    lock = json.load(open(LOCK_FILE, encoding="utf-8")) if os.path.exists(LOCK_FILE) else None
    svc_kwargs = {"channel": IBM_CHANNEL}
    if IBM_INSTANCE:
        svc_kwargs["instance"] = IBM_INSTANCE
    tok = os.getenv("IBM_QUANTUM_TOKEN") or os.getenv("QISKIT_IBM_TOKEN")
    if tok:
        svc_kwargs["token"] = tok
    try:
        service = QiskitRuntimeService(**svc_kwargs)
    except Exception:
        token = input("IBM Quantum API token: ").strip()
        svc_kwargs["token"] = token
        service = QiskitRuntimeService(**svc_kwargs)
    hw = service.backend(IBM_BACKEND_NAME)
    return hw, hw, IBM_BACKEND_NAME, lock


backend, ref_hw_backend, ibm_device_name, existing_lock = init_real_ibm_backend()
cmap, target, ref_target = backend.coupling_map, backend.target, ref_hw_backend.target
_hw_cfg = ref_hw_backend.configuration() if hasattr(ref_hw_backend, "configuration") else None
_backend_max_shots = getattr(_hw_cfg, "max_shots", None) or getattr(ref_hw_backend, "max_shots", None)
if SHOTS_PER_RUN is None:
    effective_shots_per_run = int(_backend_max_shots) if _backend_max_shots else 100000
else:
    effective_shots_per_run = min(SHOTS_PER_RUN, int(_backend_max_shots)) if _backend_max_shots else SHOTS_PER_RUN
NATIVE_2Q_NAME = next((g for g in ("cz", "ecr", "cx") if g in set(getattr(target, "operation_names", []))), "cz")
TARGET_DT_S = float(target.dt) if getattr(target, "dt", None) is not None else None
TARGET_DT_NS = TARGET_DT_S * 1e9 if TARGET_DT_S is not None else None
print(f"Real IBM QPU: {backend.name} ({ibm_device_name}) | Qubits: {backend.num_qubits} | Max Shots/Job: {_backend_max_shots} | Effective Shots/Job: {effective_shots_per_run} | SP800-90B: {find_ea_bin() or 'Fallback'}")


# For experiment: calibration metadata collection and formatting
# Returns the latest backend calibration timestamp string.
def get_cal_ts():
    p = getattr(ref_hw_backend, "properties", lambda: None)()
    return str(p.last_update_date) if p and getattr(p, "last_update_date", None) else f"IBM-Real-QPU ({ref_hw_backend.name})"


# Extracts T1, T2, readout error, and single-qubit gate calibration metrics for one qubit.
def get_qubit_cal(q_idx):
    g1n, g1e, g1d, t1u, t2u, roe, rod = "N/A", None, None, None, None, None, None
    for tc in (target, ref_target):
        for gn in ("sx", "x", "rz", "r", "prx"):
            if gn in tc and (q_idx,) in tc[gn]:
                inst = tc[gn][(q_idx,)]
                g1n = gn
                if getattr(inst, "error", None) is not None and g1e is None:
                    g1e = float(inst.error)
                if getattr(inst, "duration", None) is not None and g1d is None:
                    g1d = float(inst.duration) * 1e9
                break
        qp = tc.qubit_properties[q_idx] if getattr(tc, "qubit_properties", None) and q_idx < len(tc.qubit_properties) else None
        if qp:
            t1u = t1u or (float(qp.t1) * 1e6 if getattr(qp, "t1", None) is not None else None)
            t2u = t2u or (float(qp.t2) * 1e6 if getattr(qp, "t2", None) is not None else None)
        if "measure" in tc and (q_idx,) in tc["measure"]:
            mi = tc["measure"][(q_idx,)]
            roe = roe if roe is not None else (float(mi.error) if getattr(mi, "error", None) is not None else None)
            rod = rod if rod is not None else (float(mi.duration) * 1e9 if getattr(mi, "duration", None) is not None else None)
    return {"qubit": q_idx, "qb_name": _qb_name(ref_hw_backend, q_idx), "g1_name": g1n, "g1_err": g1e,
            "g1_dur_ns": g1d, "t1_us": t1u, "t2_us": t2u, "ro_err": roe, "ro_dur_ns": rod}


# Gathers calibration properties and combined 2Q plus readout error estimates for each qubit pair.
def collect_pair_cal(pairs_list):
    recs = []
    for c, t in pairs_list:
        g2e = next((float(tc[gn][e].error) for tc in (target, ref_target) for gn in ("cz", "ecr", "cx")
                    for e in ((c, t), (t, c)) if gn in tc and e in tc[gn] and getattr(tc[gn][e], "error", None) is not None), None)
        cp, tp = get_qubit_cal(c), get_qubit_cal(t)
        recs.append({"ctrl": c, "tgt": t, "g2_err": g2e, "ctrl_props": cp, "tgt_props": tp,
                     "cal_disagreement_est": (g2e or 0.0) + (cp["ro_err"] or 0.0) + (tp["ro_err"] or 0.0)})
    return recs


# For experiment: formats min, max, mean, and standard error statistics for a numeric list.
def fmt_stats(vals, sci=True, unit=""):
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    if not clean:
        return "N/A"
    n, f = len(clean), (".4e" if sci else ".4f")
    se = statistics.stdev(clean) / math.sqrt(n) if n > 1 else 0.0
    return f"Min={min(clean):{f}}, Max={max(clean):{f}}, Mean+/-SE={statistics.mean(clean):{f}} +/- {se:{f}}{(' ' + unit) if unit else ''}"


# For experiment: computes the SHA-256 hex digest of a file in streaming chunks.
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


# Main: 4D chaotic map expansion and XOR/Bell benchmarking metrics
# Advances the 4D trigonometric chaotic map by one iteration.
def chaos_step(x, y, z, w):
    xn = np.sin(CHAOS_A * y) + CHAOS_C * np.cos(CHAOS_A * x) + np.sin(z * w)
    yn = np.sin(CHAOS_B * x) + CHAOS_D * np.cos(CHAOS_B * y) + np.cos(x * w)
    zn = np.sin(xn * w) + np.cos(yn * z)
    wn = np.cos(xn * yn) + np.sin(zn * w)
    return xn, yn, zn, wn


# Expands raw quantum bytes using 128-byte blocks as 4D chaotic map seeds scaled by 10^k.
def expand_4d_chaos_k7(raw_bytes):
    nc = len(raw_bytes) // 128
    if nc == 0:
        return b""
    blocks = np.frombuffer(raw_bytes[:nc * 128], dtype=np.uint8).reshape(nc, 4, 32)
    seeds = (blocks.astype(np.float64) @ np.power(256.0, np.arange(31, -1, -1, dtype=np.float64))) / float((1 << 256) - 1)
    X, Y, Z, W = [seeds[:, i].copy() for i in range(4)]
    pm = np.empty((EXPANSION_FACTOR, nc), dtype=np.float64)
    for i in range(EXPANSION_FACTOR):
        X, Y, Z, W = chaos_step(X, Y, Z, W)
        pm[i, :] = np.abs(X * Y * Z * W)
    return np.floor(np.mod(pm.T.flatten() * DECIMAL_SCALE, 256.0)).astype(np.uint8).tobytes()


# For experiment: calculates the absolute lag-1 autocorrelation across a byte stream.
def lag1_autocorr(data_bytes, max_n=None):
    src = data_bytes if max_n is None else data_bytes[:max_n]
    arr = np.frombuffer(src, dtype=np.uint8).astype(np.float64)
    if arr.size < 2:
        return 0.0
    x0, x1 = arr[:-1] - np.mean(arr[:-1]), arr[1:] - np.mean(arr[1:])
    d = np.sqrt(np.sum(x0 * x0) * np.sum(x1 * x1))
    return float(np.abs(np.sum(x0 * x1) / d)) if d else 0.0


# For experiment: computes the byte-level chi-square uniformity statistic and approximate p-value.
def chi2_uniform(data_bytes):
    arr = np.frombuffer(data_bytes, dtype=np.uint8)
    if arr.size == 0:
        return 0.0, 0.0
    exp = arr.size / 256.0
    c2 = float(np.sum(((np.bincount(arr, minlength=256).astype(np.float64) - exp) ** 2) / exp))
    z = ((c2 / 255.0) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * 255.0))) / math.sqrt(2.0 / (9.0 * 255.0))
    return c2, max(0.0, min(1.0, float(0.5 * math.erfc(z / math.sqrt(2.0)))))


# Main: computes Hadamard bias, per-channel XOR stream, Bell-state disagreement, and ZZ correlation metrics.
def compute_metrics(h_raw, c_raw, pairs_list):
    ha, ca = np.frombuffer(h_raw, dtype=np.uint8), np.frombuffer(c_raw, dtype=np.uint8)
    nb, npairs = min(ha.size, ca.size), len(pairs_list)
    hm = np.unpackbits(ha[:nb], bitorder="big").reshape(nb, 8)
    cm = np.unpackbits(ca[:nb], bitorder="big").reshape(nb, 8)
    xa = np.bitwise_xor(ha[:nb], ca[:nb])
    xm = np.unpackbits(xa, bitorder="big").reshape(nb, 8)
    h1, hb, c1, cb = int(np.sum(hm)), int(hm.size), int(np.sum(cm)), int(cm.size)
    x1c = [int(v) for v in np.sum(xm, axis=0, dtype=np.int64)]
    x0c = [nb - v for v in x1c]
    tot, per_pair_dis = [0, 0, 0, 0], {}
    for bp in range(npairs):
        hist = np.bincount((hm[:, bp] << 1) | cm[:, bp], minlength=4)
        for i in range(4):
            tot[i] += int(hist[i])
        per_pair_dis[pairs_list[(npairs - 1) - bp]] = (int(hist[1]) + int(hist[2])) / max(int(np.sum(hist)), 1)
    g = sum(tot) or 1
    p00, p01, p10, p11 = [v / g for v in tot]
    hp1 = h1 / hb if hb else 0.0
    bx = {"n_bytes": nb, "xor_bytes": xa.tobytes(), "xor_file_error_rate": int(np.sum(xm)) / int(xm.size) if xm.size else 0.0,
          "h_bits": hb, "h_zeros": hb - h1, "h_ones": h1, "h_p1": hp1, "h_bias": abs(hp1 - 0.5),
          "h_monobit_z": (2 * h1 - hb) / math.sqrt(hb) if hb else 0.0,
          "c_zeros": cb - c1, "c_ones": c1, "xor_zeros_per_ch": x0c, "xor_ones_per_ch": x1c,
          "per_ctrl_qubit_p1": {pairs_list[(npairs - 1) - bp][0]: float(np.sum(hm[:, bp])) / nb for bp in range(npairs)},
          "per_channel_xor": [{"bit_pos": bp, "pair": pairs_list[(npairs - 1) - bp], "xor_0": x0c[bp], "xor_1": x1c[bp]} for bp in range(npairs)]}
    bm = {"counts": {"00": tot[0], "01": tot[1], "10": tot[2], "11": tot[3]},
          "probs": {"00": p00, "01": p01, "10": p10, "11": p11},
          "disagreement_rate": p01 + p10, "zz_correlation": (p00 + p11) - (p01 + p10),
          "per_pair_disagreement": per_pair_dis}
    return bx, bm


# For experiment: per-round and aggregated diagnostic plotting
# Plots raw/chaotic histograms, per-qubit P(1), bit balance, and chaotic sensitivity for a Hadamard round.
def save_hadamard_round_plot(base, pairs_list, h_raw, h_chaos, bx, h_c2, hc_c2, r1_h, r1_hc):
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.6), dpi=300)

    ax = axes[0, 0]
    ax.hist(np.frombuffer(h_raw, dtype=np.uint8), bins=32, range=(0, 256), density=True, alpha=0.55,
            label=f"Raw (χ²={h_c2:.1f}, |r₁|={r1_h:.4f})", color="#1D4ED8", edgecolor="black", lw=1.0)
    if len(h_chaos) > 0:
        ax.hist(np.frombuffer(h_chaos, dtype=np.uint8), bins=32, range=(0, 256), density=True,
                alpha=0.55, color="#15803D", edgecolor="black", lw=1.0,
                label=f"4D Chaos (χ²={hc_c2:.1f}, |r₁|={r1_hc:.4f})")
    ax.axhline(1.0 / 256.0, color="#DC2626", ls="--", lw=2.8, label="Uniform 1/256")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=6))
    ax.set_xlabel("Byte Value (0–255)", fontsize=18.0)
    ax.set_ylabel("Probability Density", fontsize=18.0)
    ax.grid(True, alpha=0.35)
    bottom_legend(ax, ncol=1, bbox_y=-0.24, fontsize=12.5, frame_lw=1.7)

    ax = axes[0, 1]
    cids = [c for c, _ in pairs_list]
    p1s = [bx["per_ctrl_qubit_p1"][c] for c in cids]
    for b, v in zip(ax.bar([f"Q{c}" for c in cids], p1s, width=0.58, color="#1D4ED8", edgecolor="black", lw=1.9), p1s):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.010, f"{v:.4f}", ha="center", va="bottom",
                rotation=90, fontsize=12.0, fontweight="bold")
    ax.axhline(0.5, color="#DC2626", ls="--", lw=2.8, label="Ideal P(1) = 0.50")
    ax.set_xlabel("Control Qubit (Hadamard)", fontsize=18.0)
    ax.set_ylabel("Empirical P(1)", fontsize=18.0)
    ax.set_ylim(0.38, 0.72)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, axis="y", alpha=0.35)
    bottom_legend(ax, ncol=1, bbox_y=-0.28, fontsize=13.0, frame_lw=1.7)

    ax = axes[1, 0]
    bc, ih = [bx["h_zeros"], bx["h_ones"]], bx["h_bits"] / 2.0
    for b, v in zip(ax.bar(["Bit 0", "Bit 1"], bc, width=0.48, color=["#1D4ED8", "#D97706"], edgecolor="black", lw=1.9), bc):
        ax.text(b.get_x() + b.get_width() / 2, v + ih * 0.03, f"{v:,}", ha="center", va="bottom",
                fontsize=14.0, fontweight="bold")
    ax.axhline(ih, color="#DC2626", ls="--", lw=2.8, label=f"Ideal 50% ({ih:,.0f})")
    ax.set_ylabel(f"Bit Count (of {bx['h_bits']:,})", fontsize=18.0)
    ax.set_ylim(0, max(bc + [int(ih)]) * 1.22)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=6))
    ax.grid(True, axis="y", alpha=0.35)
    bottom_legend(ax, ncol=1, bbox_y=-0.18, fontsize=13.0, frame_lw=1.7)

    ax = axes[1, 1]
    if len(h_raw) >= 128:
        seed_blk = np.frombuffer(h_raw[:128], dtype=np.uint8).reshape(4, 32).astype(np.float64)
        seeds = (seed_blk @ np.power(256.0, np.arange(31, -1, -1, dtype=np.float64))) / float((1 << 256) - 1)
        x1, y1, z1, w1 = float(seeds[0]), float(seeds[1]), float(seeds[2]), float(seeds[3])
        x2, y2, z2, w2 = x1 + 1e-12, y1, z1, w1
        xh, dh = [], []
        for _ in range(200):
            x1, y1, z1, w1 = chaos_step(x1, y1, z1, w1)
            x2, y2, z2, w2 = chaos_step(x2, y2, z2, w2)
            xh.append(x1)
            dh.append(abs(x1 - x2))
        ax.plot(range(1, 201), xh, label="Xₙ (first 128 B seed)", color="#1D4ED8", lw=2.4)
        ax.plot(range(1, 201), dh, label="|Xₙ - X'ₙ| (δ=1e-12)", color="#DC2626", lw=2.4)
        raw_span = max(max(xh + dh) - min(xh + dh), 1e-6)
        if raw_span <= 16.0:
            ax.yaxis.set_major_locator(mticker.MultipleLocator(2.0))
        else:
            ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=7))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax.set_xlabel("Iteration n", fontsize=18.0)
        ax.set_ylabel("Value", fontsize=18.0)
        ax.grid(True, alpha=0.35)
        bottom_legend(ax, ncol=1, bbox_y=-0.24, fontsize=12.5, frame_lw=1.7)
    else:
        ax.text(0.5, 0.5, f"Insufficient raw bytes ({len(h_raw)} < 128)\nfor 4D chaos seed plot",
                ha="center", va="center", transform=ax.transAxes, fontsize=14.0, fontweight="bold")
        ax.set_axis_off()

    plt.tight_layout(pad=1.8, w_pad=2.4, h_pad=4.4)
    style_and_save(fig, base, tick_size=14.5, spine_width=2.4, leg_lw=1.7)


# For experiment: plots joint Bell-state probabilities, empirical vs. calibration pair errors, XOR channel counts, and entropy summary.
def save_benchmark_round_plot(base, pcal, bx, bm, sp800):
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.6), dpi=300)

    ax = axes[0, 0]
    st = ["00", "01", "10", "11"]
    pr = [bm["probs"][s] for s in st]
    for b, v in zip(ax.bar(st, pr, width=0.54, color=["#15803D", "#DC2626", "#DC2626", "#15803D"], edgecolor="black", lw=1.8), pr):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.4f}", ha="center", va="bottom", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Joint (Ctrl, Tgt) State"); ax.set_ylabel("Probability"); ax.set_ylim(0, max(0.68, max(pr) * 1.25)); ax.grid(True, axis="y", alpha=0.35)

    ax = axes[0, 1]
    ev = [bm["per_pair_disagreement"][(p["ctrl"], p["tgt"])] for p in pcal]
    cv = [p["cal_disagreement_est"] for p in pcal]
    xi = np.arange(len(pcal))
    ax.bar(xi - 0.19, ev, width=0.36, label="Empirical P(01)+P(10)", color="#DC2626", edgecolor="black", lw=1.6)
    ax.bar(xi + 0.19, cv, width=0.36, label="Calib. 2Q + RO_c + RO_t", color="#1D4ED8", edgecolor="black", lw=1.6)
    ax.set_xticks(xi); ax.set_xticklabels([f"({p['ctrl']},{p['tgt']})" for p in pcal], rotation=28, ha="right")
    ax.set_xlabel("Isolated Physical Pairs (d > 1)"); ax.set_ylabel("Error Probability")
    ax.set_ylim(0, max(max(ev + cv), 0.01) * 1.32); ax.grid(True, axis="y", alpha=0.35)
    bottom_legend(ax, ncol=2, bbox_y=-0.26, fontsize=10.0)

    ax = axes[1, 0]
    chs = sorted(bx["per_channel_xor"], key=lambda d: d["bit_pos"])
    z0, z1, xc = [c["xor_0"] for c in chs], [c["xor_1"] for c in chs], np.arange(len(chs))
    ax.bar(xc - 0.19, z0, width=0.36, label="XOR=0 (00/11)", color="#15803D", edgecolor="black", lw=1.6)
    ax.bar(xc + 0.19, z1, width=0.36, label="XOR=1 (01/10)", color="#DC2626", edgecolor="black", lw=1.6)
    ax.set_xticks(xc); ax.set_xticklabels([f"B{c['bit_pos']}\n({c['pair'][0]},{c['pair'][1]})" for c in chs], fontsize=10.5)
    ax.set_ylabel(f"Shot Count (of {bx['n_bytes']:,})"); ax.set_ylim(0, max(z0 + z1 + [1]) * 1.18)
    ax.grid(True, axis="y", alpha=0.35)
    bottom_legend(ax, ncol=2, bbox_y=-0.22, fontsize=10.2)

    ax = axes[1, 1]
    gcm = float(np.mean([p["cal_disagreement_est"] for p in pcal])) if pcal else 0.0
    vals = [float(sp800["normalized_max_entropy"]), float(bx["xor_file_error_rate"]), gcm]
    lbls = [f"Norm. Max Ent.\n({sp800['best_estimator']}: {sp800['max_entropy_8bit']:.4f}/8)", "Global File\nEmp. Error", "Global File\nCalib. Est."]
    for b, v in zip(ax.bar(lbls, vals, width=0.48, color=["#7C3AED", "#DC2626", "#D97706"], edgecolor="black", lw=1.8), vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals + [0.005]) * 0.03, f"{v:.5f}", ha="center", va="bottom", fontsize=12.0, fontweight="bold")
    ax.set_ylabel("Normalized Metric [0–1]"); ax.set_ylim(0, max(vals + [0.02]) * 1.30); ax.grid(True, axis="y", alpha=0.35)

    plt.tight_layout(pad=1.6, w_pad=2.2, h_pad=3.8)
    style_and_save(fig, base)


# For experiment: plots aggregated zero and one bit counts across all completed rounds.
def plot_agg_01(base, rids, zeros, ones, label):
    if not rids:
        return
    n, x = len(rids), np.arange(len(rids))
    za, oa = np.asarray(zeros, dtype=np.int64), np.asarray(ones, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(max(9.4, min(12.8, 8.2 + n * 0.045)), 5.3), dpi=300)
    bw, ih = (0.38 if n <= 30 else 0.42), int(za[0] + oa[0]) / 2.0
    b0 = ax.bar(x - bw / 2, za, width=bw, label="Bit 0 Count", color="#1D4ED8", edgecolor="black", lw=1.3 if n <= 30 else 0.8)
    b1 = ax.bar(x + bw / 2, oa, width=bw, label="Bit 1 Count", color="#D97706", edgecolor="black", lw=1.3 if n <= 30 else 0.8)
    ax.axhline(ih, color="#DC2626", ls="--", lw=2.6, label=f"Ideal 50% ({ih:,.0f})")
    my = max(int(np.max(za)), int(np.max(oa)), int(ih), 1)
    ax.set_ylim(0, my * (1.28 if n <= 12 else 1.22))
    ax.set_xlim(-0.7, n - 0.3)
    if n <= 12:
        for b, v in list(zip(b0, za)) + list(zip(b1, oa)):
            ax.text(b.get_x() + b.get_width() / 2, v + my * 0.025, f"{int(v):,}",
                    ha="center", va="bottom", rotation=90, fontsize=11.0, fontweight="bold")
    ti = x if n <= 16 else (np.arange(0, n, 2) if n <= 40 else np.unique(np.append(np.arange(0, n, 5), n - 1)))
    ax.set_xticks(ti)
    ax.set_xticklabels([f"{rids[i]:03d}" for i in ti], rotation=35 if n > 12 else 0, ha="right" if n > 12 else "center")
    ax.set_xlabel(f"Samples ({label} – {n} Runs)")
    ax.set_ylabel("Bit Count per Round")
    ax.grid(axis="y", alpha=0.35)
    bottom_legend(ax, ncol=3, bbox_y=-0.20, fontsize=11.2)
    plt.tight_layout(pad=1.6)
    style_and_save(fig, base)


# For experiment: plots per-channel XOR=0 and XOR=1 shot counts across rounds in an 8-subplot grid.
def plot_agg_xor_ch(base, rids, xz, xo, pairs_list):
    if not rids:
        return
    n, x = len(rids), np.arange(len(rids))
    zm, om = np.asarray(xz, dtype=np.int64), np.asarray(xo, dtype=np.int64)
    fig, axes = plt.subplots(4, 2, figsize=(max(12.0, min(14.8, 10.8 + n * 0.04)), 11.2), dpi=300, sharex=True)
    bw, my = (0.40 if n <= 30 else 0.44), max(int(np.max(zm)), int(np.max(om)), 1)
    ti = x if n <= 16 else (np.arange(0, n, 5) if n <= 40 else np.unique(np.append(np.arange(0, n, 10), n - 1)))
    for bp, ax in enumerate(axes.flatten()):
        cq, tq = pairs_list[(len(pairs_list) - 1) - bp]
        ax.bar(x - bw / 2, zm[:, bp], width=bw, label="XOR=0 (00/11)", color="#15803D", edgecolor="black", lw=1.0 if n <= 30 else 0.55)
        ax.bar(x + bw / 2, om[:, bp], width=bw, label="XOR=1 (01/10)", color="#DC2626", edgecolor="black", lw=1.0 if n <= 30 else 0.55)
        for t in ti:
            ax.axvline(float(t), color="#4B5563", ls="--", lw=1.1, alpha=0.55, zorder=1)
        ax.set_ylim(0, my * 1.18)
        ax.set_xlim(-0.7, n - 0.3)
        ax.set_ylabel(f"Bit {bp}\nQ({cq},{tq})", fontsize=12.5)
        ax.grid(axis="y", alpha=0.35)
    for ax in axes[-1, :]:
        ax.set_xticks(ti)
        ax.set_xticklabels([f"{rids[i]:03d}" for i in ti], rotation=35 if n > 12 else 0, ha="right" if n > 12 else "center")
        ax.set_xlabel(f"Samples (001–{rids[-1]:03d})", fontsize=13.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=2,
                     prop={"size": 11.5, "weight": "bold"}, frameon=True, edgecolor="black", facecolor="white")
    leg.get_frame().set_linewidth(1.5)
    plt.tight_layout(rect=[0, 0.05, 1, 1], h_pad=1.2, w_pad=2.0)
    fig.savefig(f"{base}.pdf", dpi=300, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.16)
    fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.16)
    plt.close(fig)


# For experiment: plots longitudinal parity disagreement, Hadamard bias, and ZZ correlation trends across rounds.
def plot_agg_trend(base, hist):
    if not hist:
        return
    n, x = len(hist), np.arange(len(hist))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.8, 8.2), dpi=300, sharex=True)
    a1.plot(x, [r["disagreement_rate"] for r in hist], marker="o", ms=8, lw=2.6, color="#DC2626", label="Parity Disagreement P(01)+P(10)")
    a1.plot(x, [r["h_bias"] for r in hist], marker="s", ms=7.5, lw=2.4, color="#1D4ED8", label="Hadamard Bias |P(1)-0.5|")
    a1.set_ylabel("Error / Bias Rate")
    a1.grid(True, alpha=0.35)
    bottom_legend(a1, ncol=2, bbox_y=-0.16, fontsize=11.0)

    a2.plot(x, [r["zz_correlation"] for r in hist], marker="D", ms=7.5, lw=2.6, color="#15803D", label="ZZ Correlation ⟨Z₁Z₂⟩")
    a2.axhline(1.0, color="#4B5563", ls="--", lw=2.2, label="Ideal Bell ⟨Z₁Z₂⟩ = 1.0")
    a2.set_ylabel("⟨Z₁Z₂⟩ Correlation")
    a2.set_xlabel("Round Folder Index")
    a2.grid(True, alpha=0.35)
    bottom_legend(a2, ncol=2, bbox_y=-0.22, fontsize=11.0)

    ti = x if n <= 20 else np.arange(0, n, max(1, n // 15))
    a2.set_xticks(ti)
    a2.set_xticklabels([f"{hist[i]['run_idx']:03d}" for i in ti], rotation=30 if n > 12 else 0)
    plt.tight_layout(pad=1.6, h_pad=3.2)
    style_and_save(fig, base)


# For experiment: evaluates chi-square and lag-1 correlation sensitivity across decimal scaling exponents k=1..16.
def plot_decimal_channel_analysis(base, raw_bytes, k_sel=7, n_blocks_cap=8192):
    nc_all = len(raw_bytes) // 128
    if nc_all == 0:
        return
    nc = min(nc_all, n_blocks_cap)
    blocks = np.frombuffer(raw_bytes[:nc * 128], dtype=np.uint8).reshape(nc, 4, 32)
    seeds = (blocks.astype(np.float64) @ np.power(256.0, np.arange(31, -1, -1, dtype=np.float64))) / float((1 << 256) - 1)

    X, Y, Z, W = [seeds[:, i].copy() for i in range(4)]
    pm = np.empty((nc, EXPANSION_FACTOR), dtype=np.float64)
    for i in range(EXPANSION_FACTOR):
        X, Y, Z, W = chaos_step(X, Y, Z, W)
        pm[:, i] = np.abs(X * Y * Z * W)

    ks = list(range(1, 17))
    major_ks = [1, 4, 7, 10, 13, 16]
    chi2_mean, chi2_se = [], []
    r1_mean, r1_se = [], []
    exp = EXPANSION_FACTOR / 256.0

    for k in ks:
        scale = 10.0 ** k
        bmat = np.floor(np.mod(pm * scale, 256.0)).astype(np.uint8)
        c2_vals = np.empty(nc, dtype=np.float64)
        r1_vals = np.empty(nc, dtype=np.float64)
        for bi in range(nc):
            arr = bmat[bi]
            cnt = np.bincount(arr, minlength=256).astype(np.float64)
            c2_vals[bi] = np.sum(((cnt - exp) ** 2) / exp)
            f = arr.astype(np.float64)
            x0, x1 = f[:-1] - f[:-1].mean(), f[1:] - f[1:].mean()
            den = np.sqrt(np.sum(x0 * x0) * np.sum(x1 * x1))
            r1_vals[bi] = abs(np.sum(x0 * x1) / den) if den > 0 else 0.0

        chi2_mean.append(float(np.mean(c2_vals)))
        chi2_se.append(float(np.std(c2_vals, ddof=1) / math.sqrt(nc)) if nc > 1 else 0.0)
        r1_mean.append(float(np.mean(r1_vals)))
        r1_se.append(float(np.std(r1_vals, ddof=1) / math.sqrt(nc)) if nc > 1 else 0.0)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.2, 6.2), dpi=300)
    idx_sel = ks.index(k_sel)

    a1.axvspan(13.8, 16.5, color="#FCA5A5", alpha=0.30, label="Float64 Precision Limit")
    a1.errorbar(ks, chi2_mean, yerr=chi2_se, fmt="-o", color="#1D4ED8", ecolor="#D97706",
                elinewidth=2.6, capsize=5.0, capthick=2.2, lw=2.8, ms=7.0, label=f"Mean χ² (N={nc})")
    a1.axhline(310.46, color="#DC2626", ls="--", lw=2.8, label="Critical χ²₀.₀₁ (310.46)")
    a1.axvline(k_sel, color="#047857", ls="--", lw=2.8, label=f"Selected (k={k_sel})")
    a1.set_yscale("log")
    chi2_min = min(max(m - s, 1e-6) for m, s in zip(chi2_mean, chi2_se))
    chi2_max = max(m + s for m, s in zip(chi2_mean, chi2_se))
    y_lo1 = max(min(chi2_min * 0.78, 95.0), 1e-6)
    y_hi1 = max(chi2_max * 1.45, chi2_mean[idx_sel] * 12.0)
    a1.set_ylim(y_lo1, y_hi1)

    pow_min = max(0, int(math.floor(math.log10(y_lo1))))
    pow_max = int(math.ceil(math.log10(y_hi1)))
    vis_ticks = [10 ** p for p in range(pow_min, pow_max + 1) if y_lo1 * 0.99 <= 10 ** p <= y_hi1 * 1.01]
    if not vis_ticks:
        vis_ticks = [10 ** p for p in range(pow_min, pow_max + 1)]

    a1.yaxis.set_major_locator(mticker.FixedLocator(vis_ticks))
    a1.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: rf"$\mathbf{{10^{{{int(round(math.log10(v)))}}}}}$" if v > 0 else "")
    )
    a1.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=15))
    a1.yaxis.set_minor_formatter(mticker.NullFormatter())
    a1.tick_params(axis="y", which="minor", labelleft=False)
    a1.set_xlabel("Decimal Precision (k in 10ᵏ)", fontsize=20.5, labelpad=8)
    a1.set_ylabel("χ² Statistic (Log)", fontsize=20.5, labelpad=6)
    a1.grid(True, which="both", ls="--", alpha=0.35)
    a1.text(
        k_sel + 0.45, chi2_mean[idx_sel] * 2.6,
        f"χ² = {chi2_mean[idx_sel]:.2f}\n± {chi2_se[idx_sel]:.2f}",
        fontsize=16.0, fontweight="bold", color="#065F46",
        ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#047857", lw=1.8),
    )

    a2.axvspan(13.8, 16.5, color="#FCA5A5", alpha=0.30, label="Float64 Precision Limit")
    a2.errorbar(ks, r1_mean, yerr=r1_se, fmt="-o", color="#1D4ED8", ecolor="#D97706",
                elinewidth=2.6, capsize=5.0, capthick=2.2, lw=2.8, ms=7.0, label=f"Mean |r₁| (N={nc})")
    a2.axvline(k_sel, color="#047857", ls="--", lw=2.8, label=f"Selected (k={k_sel})")
    r1_lo = min(m - s for m, s in zip(r1_mean, r1_se))
    r1_hi = max(m + s for m, s in zip(r1_mean, r1_se))
    r1_span = max(r1_hi - r1_lo, 1e-4)
    y_lo2, y_hi2 = a2.get_ylim()
    a2.set_ylim(y_lo2, y_hi2 + r1_span * 0.08)
    if r1_span <= 0.012:
        a2.yaxis.set_major_locator(mticker.MultipleLocator(0.001))
    elif r1_span <= 0.025:
        a2.yaxis.set_major_locator(mticker.MultipleLocator(0.002))
    else:
        a2.yaxis.set_major_locator(mticker.MaxNLocator(nbins=8))
    a2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    a2.set_xlabel("Decimal Precision (k in 10ᵏ)", fontsize=20.5, labelpad=8)
    a2.set_ylabel("Abs. Lag-1 Correlation |r₁|", fontsize=20.5, labelpad=6)
    a2.grid(True, which="major", ls="--", alpha=0.35)
    a2.text(
        k_sel + 0.45, r1_mean[idx_sel] + r1_span * 0.22,
        f"|r₁| = {r1_mean[idx_sel]:.4f}\n± {r1_se[idx_sel]:.4f}",
        fontsize=16.0, fontweight="bold", color="#065F46",
        ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#047857", lw=1.8),
    )

    for ax in (a1, a2):
        ax.set_xticks(major_ks)
        ax.set_xticks(ks, minor=True)
        ax.set_xlim(0.5, 16.5)
        for sp in ax.spines.values():
            sp.set_linewidth(2.4)
        ax.tick_params(axis="x", which="major", labelsize=16.0, width=2.4, length=7.0)
        ax.tick_params(axis="y", which="major", labelsize=15.0, width=2.4, length=7.0)
        ax.tick_params(axis="x", which="minor", width=1.6, length=4.5)
        ax.tick_params(axis="y", which="minor", width=1.6, length=4.5)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontweight("bold")

    fig.tight_layout(rect=[0.0, 0.19, 1.0, 1.0], w_pad=2.6)
    h1, l1 = a1.get_legend_handles_labels()
    leg = fig.legend(
        h1, l1,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
        prop={"size": 17.0, "weight": "bold"},
        frameon=True,
        edgecolor="black",
        facecolor="white",
        columnspacing=1.8,
        handlelength=2.2,
        handletextpad=0.6,
        borderpad=0.5,
    )
    leg.get_frame().set_linewidth(1.8)
    fig.savefig(f"{base}.pdf", dpi=300, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.14)
    fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.14)
    plt.close(fig)


# For experiment: plots base versus perturbed trajectories for all four chaotic state variables over 50 iterations.
def plot_chaotic_evolution_trajectories(base, raw_bytes, steps=50, delta=1e-12, div_thr=0.1):
    if len(raw_bytes) < 128:
        return
    seed_blk = np.frombuffer(raw_bytes[:128], dtype=np.uint8).reshape(4, 32).astype(np.float64)
    seeds = (seed_blk @ np.power(256.0, np.arange(31, -1, -1, dtype=np.float64))) / float((1 << 256) - 1)

    x1, y1, z1, w1 = [float(s) for s in seeds]
    x2, y2, z2, w2 = x1 + delta, y1, z1, w1
    hist1 = [[x1], [y1], [z1], [w1]]
    hist2 = [[x2], [y2], [z2], [w2]]
    for _ in range(steps):
        x1, y1, z1, w1 = chaos_step(x1, y1, z1, w1)
        x2, y2, z2, w2 = chaos_step(x2, y2, z2, w2)
        for j, (v1, v2) in enumerate(((x1, x2), (y1, y2), (z1, z2), (w1, w2))):
            hist1[j].append(v1)
            hist2[j].append(v2)

    names = ["X", "Y", "Z", "W"]
    it = np.arange(steps + 1)
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.0), dpi=300)

    for ax, nm, s1, s2 in zip(axes.flatten(), names, hist1, hist2):
        a1_arr, a2_arr = np.asarray(s1), np.asarray(s2)
        ax.plot(it, a1_arr, color="#1E3A8A", lw=2.8, label="Base Sₙ")
        ax.plot(it, a2_arr, color="#B91C1C", lw=2.5, ls="--", label="Perturbed S'ₙ (δ=10⁻¹²)")

        raw_lo = float(min(np.min(a1_arr), np.min(a2_arr)))
        raw_hi = float(max(np.max(a1_arr), np.max(a2_arr)))
        raw_span = max(raw_hi - raw_lo, 1e-6)
        y_lo = raw_lo - 0.08 * raw_span
        y_hi = raw_hi + 0.16 * raw_span
        ax.set_ylim(y_lo, y_hi)

        y_span = y_hi - y_lo
        if y_span <= 6.0:
            ax.yaxis.set_major_locator(mticker.MultipleLocator(1.0))
        elif y_span <= 16.0:
            ax.yaxis.set_major_locator(mticker.MultipleLocator(2.0))
        elif y_span <= 32.0:
            ax.yaxis.set_major_locator(mticker.MultipleLocator(4.0))
        else:
            ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=7))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))

        div_idx = np.where(np.abs(a1_arr - a2_arr) > div_thr)[0]
        if div_idx.size > 0:
            dn = int(div_idx[0])
            ax.axvline(dn, color="#065F46", lw=2.8, ls="-.", label="Divergence (|Sₙ−S'ₙ|>0.1)")
            ha_lbl, x_lbl = ("right", dn - 1.2) if dn >= 10 else ("left", dn + 1.2)
            ax.text(
                x_lbl, 0.95, f"n={dn}",
                transform=ax.get_xaxis_transform(),
                ha=ha_lbl, va="top",
                fontsize=16.0, fontweight="bold", color="#065F46",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#065F46", lw=1.8),
                zorder=8,
            )

        ax.set_xlim(0, steps)
        ax.set_xlabel("Iteration Step (n)", fontsize=20.0, labelpad=6)
        ax.set_ylabel(f"State Value {nm}ₙ", fontsize=20.0, labelpad=5)
        ax.grid(True, ls=":", alpha=0.55)
        for sp in ax.spines.values():
            sp.set_linewidth(2.4)
        ax.tick_params(axis="both", which="major", labelsize=16.0, width=2.4, length=6.5)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontweight("bold")

    fig.tight_layout(rect=[0.0, 0.09, 1.0, 1.0], h_pad=1.6, w_pad=2.0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    leg = fig.legend(
        handles, labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
        prop={"size": 16.5, "weight": "bold"},
        frameon=True,
        edgecolor="black",
        facecolor="white",
        columnspacing=1.2,
        handlelength=1.9,
        handletextpad=0.5,
        borderpad=0.45,
    )
    leg.get_frame().set_linewidth(1.8)
    fig.savefig(f"{base}.pdf", dpi=300, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.16)
    fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.16)
    plt.close(fig)


# For experiment: plots the byte histogram and consecutive byte-pair density heatmap for the expanded output.
def plot_expanded_histogram_and_scatter(base, expanded_bytes):
    if len(expanded_bytes) < 2:
        return
    arr = np.frombuffer(expanded_bytes, dtype=np.uint8)
    nbins = 32
    ideal = arr.size / float(nbins)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.2, 5.8), dpi=300)

    a1.hist(
        arr,
        bins=nbins,
        range=(0, 256),
        color="#3B82F6",
        edgecolor="black",
        linewidth=0.9,
        alpha=0.88,
    )
    a1.axhline(ideal, color="#DC2626", ls="--", lw=2.8, label=f"Ideal Uniform ({ideal:,.0f})")
    a1.set_xlim(0, 256)
    a1.yaxis.set_major_locator(mticker.MaxNLocator(nbins=6))
    a1.set_xlabel("Byte Value (0–255)", fontsize=19.0, labelpad=6)
    a1.set_ylabel("Frequency", fontsize=19.0, labelpad=6)
    a1.grid(True, axis="y", ls="--", alpha=0.35)
    bottom_legend(a1, ncol=1, bbox_y=-0.24, fontsize=15.5, frame_lw=1.8)

    pair_idx = arr[:-1].astype(np.int32) * 256 + arr[1:].astype(np.int32)
    mat = np.bincount(pair_idx, minlength=65536).reshape(256, 256)
    im = a2.imshow(
        mat.T,
        origin="lower",
        extent=[0, 255, 0, 255],
        cmap="viridis",
        aspect="auto",
        interpolation="nearest",
    )
    a2.set_xlim(0, 255)
    a2.set_ylim(0, 255)
    a2.xaxis.set_major_locator(mticker.MultipleLocator(50))
    a2.yaxis.set_major_locator(mticker.MultipleLocator(50))
    a2.set_xlabel("Current Byte (Bₙ)", fontsize=19.0, labelpad=6)
    a2.set_ylabel("Next Byte (Bₙ₊₁)", fontsize=19.0, labelpad=6)

    cbar = fig.colorbar(im, ax=a2, fraction=0.046, pad=0.04)
    cbar.locator = mticker.MaxNLocator(nbins=6)
    cbar.update_ticks()
    cbar.set_label("Pair Frequency", fontsize=17.5, fontweight="bold")
    cbar.outline.set_linewidth(2.2)
    cbar.ax.tick_params(labelsize=15.0, width=2.2, length=5.5)
    for lbl in cbar.ax.get_yticklabels():
        lbl.set_fontweight("bold")

    plt.tight_layout(pad=1.6, w_pad=2.4)
    style_and_save(fig, base, tick_size=15.5, spine_width=2.4, leg_lw=1.8)


# For experiment: plots per-sample chi-square and lag-1 autocorrelation pass/fail bars for the hybrid chaos output.
def plot_agg_hybrid_chi2_and_r1(base, hist):
    if not hist:
        return
    n = len(hist)
    x = np.arange(n)
    rids = [int(r["run_idx"]) for r in hist]
    chi2s = np.asarray([float(r.get("h_chaos_chi2", 0.0)) for r in hist], dtype=np.float64)
    r1s = np.asarray([float(r.get("r1_h_chaos", 0.0)) for r in hist], dtype=np.float64)

    n_bytes_eff = max(int(TARGET_BYTES // 128) * EXPANSION_FACTOR, 1)
    r1_bound = 2.576 / math.sqrt(n_bytes_eff)
    chi2_mean = float(np.mean(chi2s))
    r1_mean = float(np.mean(r1s))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=300)

    c1 = ["#DC2626" if v >= 310.46 else "#1D4ED8" for v in chi2s]
    a1.bar(x, chi2s, width=0.72, color=c1, edgecolor="black", lw=0.8 if n > 20 else 1.2)
    a1.axhline(chi2_mean, color="#D97706", ls="--", lw=2.2, label=f"Mean χ² ({chi2_mean:.2f})")
    a1.axhline(310.46, color="#7C3AED", ls="-.", lw=2.4, label="α=0.01 (310.46)")
    a1.set_ylim(0, max(360.0, float(np.max(chi2s)) * 1.15))
    a1.set_ylabel("Chi-Square Statistic (χ²)")
    a1.set_xlabel(f"Hybrid Sample Index (S{rids[0]}–S{rids[-1]})")
    a1.grid(True, axis="y", alpha=0.35)

    c2 = ["#DC2626" if v >= r1_bound else "#1D4ED8" for v in r1s]
    a2.bar(x, r1s, width=0.72, color=c2, edgecolor="black", lw=0.8 if n > 20 else 1.2)
    a2.axhline(r1_mean, color="#D97706", ls="--", lw=2.2, label=f"Mean |r₁| ({r1_mean:.6f})")
    a2.axhline(r1_bound, color="#7C3AED", ls="-.", lw=2.4, label=f"α=0.01 Bound ({r1_bound:.6f})")
    a2.set_ylim(0, max(r1_bound * 1.25, float(np.max(r1s)) * 1.25))
    a2.set_ylabel("Lag-1 Autocorrelation |r₁|")
    a2.set_xlabel(f"Hybrid Sample Index (S{rids[0]}–S{rids[-1]})")
    a2.grid(True, axis="y", alpha=0.35)

    ti = x if n <= 12 else np.unique(np.append(np.arange(0, n, max(1, n // 5)), n - 1))
    for ax in (a1, a2):
        ax.set_xticks(ti)
        ax.set_xticklabels([f"S{rids[i]}" for i in ti], rotation=30, ha="right")

    h1_extra = [
        mlines.Line2D([], [], color="#1D4ED8", marker="s", ms=10, ls="None", label="PASS (χ² < α₀.₀₁)"),
        mlines.Line2D([], [], color="#DC2626", marker="s", ms=10, ls="None", label="FAIL (χ² ≥ α₀.₀₁)"),
    ]
    h2_extra = [
        mlines.Line2D([], [], color="#1D4ED8", marker="s", ms=10, ls="None", label="PASS (|r₁| < 2.576/√N)"),
        mlines.Line2D([], [], color="#DC2626", marker="s", ms=10, ls="None", label="FAIL (|r₁| ≥ 2.576/√N)"),
    ]
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a1.legend(h1_extra + h1, [item.get_label() for item in h1_extra] + l1,
              loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2,
              prop={"size": 10.0, "weight": "bold"}, frameon=True, edgecolor="black")
    a2.legend(h2_extra + h2, [item.get_label() for item in h2_extra] + l2,
              loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2,
              prop={"size": 10.0, "weight": "bold"}, frameon=True, edgecolor="black")

    plt.tight_layout(pad=1.6, w_pad=2.4)
    style_and_save(fig, base, pad_inches=0.18)


# Main: qubit layout locking and Hadamard/CNOT circuit transpilation
os.makedirs(HADAMARD_ROOT, exist_ok=True)
os.makedirs(BENCHMARK_ROOT, exist_ok=True)
if existing_lock and existing_lock.get("backend_name") == backend.name and existing_lock.get("ibm_device") == ibm_device_name and len(existing_lock.get("selected_pairs", [])) == NUM_ISOLATED_PAIRS:
    selected_pairs = [(int(p[0]), int(p[1])) for p in existing_lock["selected_pairs"]]
else:
    selected_pairs = _find_isolated_pairs(cmap, NUM_ISOLATED_PAIRS)
    if len(selected_pairs) < NUM_ISOLATED_PAIRS:
        raise ValueError(f"Found only {len(selected_pairs)} isolated pairs on {ibm_device_name}.")
    json.dump({"backend_name": backend.name, "ref_backend_name": ref_hw_backend.name, "ibm_device": ibm_device_name,
               "num_qubits": int(backend.num_qubits), "circuit_qubits": CIRCUIT_QUBITS,
               "selected_pairs": [[c, t] for c, t in selected_pairs],
               "selected_pairs_qb": [[_qb_name(ref_hw_backend, c), _qb_name(ref_hw_backend, t)] for c, t in selected_pairs],
               "pinned_at": datetime.now().isoformat(timespec="seconds")}, open(LOCK_FILE, "w", encoding="utf-8"), indent=2)

total_pairs = len(selected_pairs)
ctrl_qs, tgt_qs = [c for c, _ in selected_pairs], [t for _, t in selected_pairs]
phys_layout = [q for p in selected_pairs for q in p]
min_dist = min(cmap.distance(q1, q2) for i, p1 in enumerate(selected_pairs) for j, p2 in enumerate(selected_pairs) if i < j for q1 in p1 for q2 in p2)

qr, m1, m2 = QuantumRegister(CIRCUIT_QUBITS, "q"), ClassicalRegister(total_pairs, "m1_hadamard"), ClassicalRegister(total_pairs, "m2_cnot")
qc = QuantumCircuit(qr, m1, m2)
for i in range(total_pairs):
    qc.h(qr[2 * i]); qc.cx(qr[2 * i], qr[2 * i + 1]); qc.barrier(qr[2 * i], qr[2 * i + 1])
    qc.measure(qr[2 * i], m1[i]); qc.measure(qr[2 * i + 1], m2[i])

transpiled_qc = transpile(qc, backend=backend, initial_layout=phys_layout, optimization_level=1)
ops = {k: int(v) for k, v in dict(transpiled_qc.count_ops()).items() if k not in {"barrier", "delay"}}

if ops.get("swap", 0) > 0:
    raise RuntimeError(f"Unexpected SWAP gate inserted! ops={ops} | layout={phys_layout}")

two_q = {"cz", "ecr", "cx", "swap", "rzz", "cp"}
compile_info = {"depth": int(transpiled_qc.depth()), "count_2q": sum(v for k, v in ops.items() if k in two_q),
                "count_1q": sum(v for k, v in ops.items() if k not in (two_q | {"measure", "reset"}))}
print(f"Selected {total_pairs} isolated pairs (min_dist={min_dist}): {selected_pairs}")
print(f"Transpiled: depth={compile_info['depth']} | SWAP=0 | ops={ops}")


# For experiment: circuit and hardware topology rendering
# Retrieves default 2D coordinates for the coupling map or computes a Kamada-Kawai layout fallback.
def _extract_grid_coords_from_cmap(cmap_obj, nq):
    try:
        from qiskit.visualization.gate_map import _DEFAULT_COORDINATES
        if nq in _DEFAULT_COORDINATES:
            return {i: (float(c[1]), -float(c[0])) for i, c in enumerate(_DEFAULT_COORDINATES[nq])}
    except Exception:
        pass

    adj = {i: set() for i in range(nq)}
    for u, v in cmap_obj.get_edges():
        u, v = int(u), int(v)
        if u != v:
            adj[u].add(v)
            adj[v].add(u)

    g = rx.PyGraph()
    g.add_nodes_from(range(nq))
    seen_e = set()
    for u in range(nq):
        for v in adj[u]:
            if (min(u, v), max(u, v)) not in seen_e:
                seen_e.add((min(u, v), max(u, v)))
                g.add_edge(u, v, 1.0)
    kk = rx.kamada_kawai_layout(g, weight_fn=lambda _: 1.0, scale=14.0)
    return {n: (float(kk[n][0]), float(kk[n][1])) for n in range(nq)}


# For experiment: renders active control/target qubits, paired links, and 1-hop idle buffer neighbors as a topology graph.
def _render_topo(base, cq, tq, pairs_hl):
    cq_set, tq_set = set(cq), set(tq)
    active = cq_set | tq_set
    hl_edges = {(min(u, v), max(u, v)) for u, v in pairs_hl}

    adj = {}
    for u, v in cmap.get_edges():
        u, v = int(u), int(v)
        if u != v:
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)

    passive = set()
    for q in active:
        for nb in adj.get(q, ()):
            if nb not in active:
                passive.add(nb)

    keep_set = active | passive

    sub_adj = {q: set() for q in keep_set}
    sub_edges = set()
    for u in keep_set:
        for v in adj.get(u, ()):
            if v in keep_set:
                sub_adj[u].add(v)
                sub_adj[v].add(u)
                sub_edges.add((min(u, v), max(u, v)))

    visited = set()
    comps = []
    for q in sorted(keep_set):
        if q in visited:
            continue
        comp = []
        dq = deque([q])
        visited.add(q)
        while dq:
            cur = dq.popleft()
            comp.append(cur)
            for nb in sorted(sub_adj[cur]):
                if nb not in visited:
                    visited.add(nb)
                    dq.append(nb)
        comps.append(sorted(comp))

    comps.sort(key=lambda c: (-len(c), c[0]))

    pos = {}
    cur_x = 0.0
    dx, dy = 1.05, 1.05

    for comp in comps:
        if len(comp) <= 4:
            for i, node in enumerate(comp):
                pos[node] = (cur_x, i * dy * 0.95)
            cur_x += dx * 1.45
        else:
            root = min(comp, key=lambda n: (len(sub_adj[n]), n))
            order = []
            seen = {root}
            dq = deque([root])
            while dq:
                u = dq.popleft()
                order.append(u)
                for v in sorted(sub_adj[u]):
                    if v not in seen:
                        seen.add(v)
                        dq.append(v)

            ncols = 2 if len(order) <= 8 else 3
            for idx, node in enumerate(order):
                r, c = divmod(idx, ncols)
                col = c if r % 2 == 0 else (ncols - 1 - c)
                pos[node] = (cur_x + col * dx, -r * dy)
            cur_x += ncols * dx + 0.55

    all_ys = [y for _, y in pos.values()]
    y_mid = (min(all_ys) + max(all_ys)) / 2.0
    for comp in comps:
        cys = [pos[n][1] for n in comp]
        cmid = (min(cys) + max(cys)) / 2.0
        for n in comp:
            x, y = pos[n]
            pos[n] = (x, y - cmid + y_mid)

    xs = [x for x, _ in pos.values()]
    ys = [y for _, y in pos.values()]

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=300)

    for u, v in sorted(sub_edges):
        is_hl = (u, v) in hl_edges
        ax.plot(
            [pos[u][0], pos[v][0]],
            [pos[u][1], pos[v][1]],
            color="#4338CA" if is_hl else "#94A3B8",
            lw=4.8 if is_hl else 2.6,
            solid_capstyle="round",
            zorder=2 if is_hl else 1,
        )

    for nodes, fc, ec, tc, sz, lw, fs in [
        (sorted(passive), "#E2E8F0", "#64748B", "#0F172A", 760, 1.8, 10.5),
        (sorted(cq_set),  "#4338CA", "#312E81", "#FFFFFF", 920, 2.2, 11.0),
        (sorted(tq_set),  "#047857", "#064E3B", "#FFFFFF", 920, 2.2, 11.0),
    ]:
        if nodes:
            ax.scatter(
                [pos[q][0] for q in nodes],
                [pos[q][1] for q in nodes],
                s=sz, facecolor=fc, edgecolors=ec, linewidths=lw, zorder=5,
            )
            for q in nodes:
                ax.text(
                    pos[q][0], pos[q][1], str(q),
                    ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=7,
                )

    ax.set_xlim(min(xs) - 0.75, max(xs) + 0.75)
    ax.set_ylim(min(ys) - 0.75, max(ys) + 0.75)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    handles = [
        mlines.Line2D([], [], color="#4338CA", marker="o", ms=10, ls="None", label=f"Ctrl [H] ({len(cq)}): {cq}")
    ]
    if tq:
        handles.append(
            mlines.Line2D([], [], color="#047857", marker="o", ms=10, ls="None", label=f"Tgt [{NATIVE_2Q_NAME.upper()}] ({len(tq)}): {tq}")
        )
    if pairs_hl:
        handles.append(
            mlines.Line2D([], [], color="#4338CA", lw=3.8, label=f"Isolated Pairs ({len(pairs_hl)}, d_buf >= {min_dist})")
        )
    handles.append(
        mlines.Line2D([], [], color="#E2E8F0", marker="o", markeredgecolor="#64748B", ms=10, ls="None", label=f"1-hop Idle Buffer ({len(passive)})")
    )

    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
        prop={"size": 9.2, "weight": "bold"},
        frameon=True,
        edgecolor="black",
        facecolor="white",
    )
    leg.get_frame().set_linewidth(1.4)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.17)
    fig.savefig(f"{base}.pdf", dpi=300, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.14)
    fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.14)
    plt.close(fig)


_cs = {"fontsize": 12.5, "subfontsize": 9.5, "linecolor": "#000000", "textcolor": "#000000", "gatetextcolor": "#000000"}

fig_16q = transpiled_qc.draw(output="mpl", idle_wires=False, fold=-1, scale=1.15, style=_cs)
fig_16q.subplots_adjust(left=0.14, right=0.98, top=0.96, bottom=0.06)
style_and_save(fig_16q, "circuit_16q_physical", pad_inches=0.30)

qh8, mh8 = QuantumRegister(total_pairs, "q_h"), ClassicalRegister(total_pairs, "m1_hadamard")
qc8 = QuantumCircuit(qh8, mh8)
for i in range(total_pairs):
    qc8.h(qh8[i]); qc8.barrier(qh8[i]); qc8.measure(qh8[i], mh8[i])
fig_8q = transpile(qc8, backend=backend, initial_layout=ctrl_qs, optimization_level=1).draw(output="mpl", idle_wires=False, fold=-1, scale=1.15, style=_cs)
fig_8q.subplots_adjust(left=0.14, right=0.98, top=0.96, bottom=0.06)
style_and_save(fig_8q, "circuit_8q_hadamard", pad_inches=0.30)

_render_topo("topology_16q_pairs", ctrl_qs, tgt_qs, selected_pairs)
_render_topo("topology_8q_hadamard", ctrl_qs, [], [])


# For experiment: report generation, logs, tables, and aggregate history updates
# Finds the next unused sequential run index across Hadamard and Benchmark folders.
def next_run_idx():
    i = 1
    while os.path.exists(os.path.join(HADAMARD_ROOT, f"Hadamard{i:03d}")) or os.path.exists(os.path.join(BENCHMARK_ROOT, f"Benchmark{i:03d}")):
        i += 1
    return i


# Formats a single qubit's calibration dictionary into a readable metadata line.
def fmt_q_line(role, qp):
    g1 = f"{qp['g1_name'].upper()}(Err={qp['g1_err']:.4e}, Dur={qp['g1_dur_ns']:.2f}ns)" if qp["g1_err"] is not None and qp["g1_dur_ns"] is not None else "1Q=N/A"
    ro = f"RO(Err={qp['ro_err']:.4e}, Dur={qp['ro_dur_ns']:.2f}ns)" if qp["ro_err"] is not None and qp["ro_dur_ns"] is not None else "RO=N/A"
    t1, t2 = (f"{qp['t1_us']:.2f}us" if qp["t1_us"] is not None else "N/A"), (f"{qp['t2_us']:.2f}us" if qp["t2_us"] is not None else "N/A")
    return f"  {role} {qp['qubit']:3d} [{qp['qb_name']}] -> T1={t1}, T2={t2}, {ro}, {g1}"


# Writes a stratified summary table grouping completed rounds by normalized entropy health tier.
def write_stratified_health_table_txt(hist, out_path=AGG_STRATIFIED_TABLE_FILE):
    tiers = [
        ("HEALTHY",  "Healthy",  "p <= 0.05",         "[0, 0.0740]"),
        ("MODERATE", "Moderate", "0.05 < p <= 0.10",  "(0.0740, 0.1520]"),
        ("ELEVATED", "Elevated", "0.10 < p <= 0.20",  "(0.1520, 0.3219]"),
        ("DEGRADED", "Degraded", "0.20 < p <= 0.25",  "(0.3219, 0.4150]"),
        ("CRITICAL", "Critical", "p > 0.25",          "(0.4150, 1.0000]"),
    ]

    def _mean_se_minmax(vals):
        clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
        if not clean:
            return "N/A"
        m = statistics.mean(clean)
        se = statistics.stdev(clean) / math.sqrt(len(clean)) if len(clean) > 1 else 0.0
        return f"{m:.4f}+/-{se:.4f} [{min(clean):.4f},{max(clean):.4f}]"

    total_n = len(hist)
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

    header = (
        f"STRATIFIED COMPARISON OF CONVENTIONAL ERROR METRICS AND H_norm HEALTH TIERS (N={total_n} ROUNDS)\n"
        f"{'=' * 168}\n"
        f"UTC: {now_utc} | Backend: {backend.name} ({ibm_device_name})\n\n"
        f"{'Health Tier':<11} | {'Ref. Error (p)':<17} | {'H_norm Range':<18} | "
        f"{'Rounds (n, %)':<15} | {'Calib. E_cal (Mean+/-SE [Min,Max])':<34} | "
        f"{'Emp. P(XOR=1) (Mean+/-SE [Min,Max])':<35} | {'<Z1 Z2> (Mean+/-SE [Min,Max])':<34}\n"
        f"{'-' * 168}\n"
    )

    lines = [header]
    for status_key, label, p_ref, h_rng in tiers:
        sub = [r for r in hist if str(r.get("health_status", "")).upper() == status_key]
        cnt = len(sub)
        pct = (100.0 * cnt / total_n) if total_n > 0 else 0.0
        rounds_str = f"{cnt} ({pct:.1f}%)"

        cal_str = _mean_se_minmax([r.get("global_cal_error_est") for r in sub])
        emp_str = _mean_se_minmax([r.get("xor_file_error_rate") for r in sub])
        zz_str  = _mean_se_minmax([r.get("zz_correlation") for r in sub])

        lines.append(
            f"{label:<11} | {p_ref:<17} | {h_rng:<18} | "
            f"{rounds_str:<15} | {cal_str:<34} | {emp_str:<35} | {zz_str:<34}\n"
        )

    lines.append(f"{'=' * 168}\n")
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


# Regenerates all aggregated metadata text reports, stratified tables, and longitudinal plots.
def update_aggregates(hist):
    if not hist:
        return
    nr, now_utc = len(hist), datetime.now(timezone.utc).isoformat(timespec="seconds")
    dt_l = f"{TARGET_DT_NS:.4f} ns ({TARGET_DT_S:.4e} s)" if TARGET_DT_NS is not None else "N/A"
    with open(AGG_HADAMARD_META_FILE, "w", encoding="utf-8") as f:
        f.write(f"AGGREGATED HADAMARD METADATA ({nr} ROUNDS)\n{'='*84}\nUTC: {now_utc} | Backend: {backend.name} ({ibm_device_name}, dt={dt_l})\n"
                f"P(1): {fmt_stats([r['h_p1'] for r in hist], False)} | Bias: {fmt_stats([r['h_bias'] for r in hist])}\n"
                f"Raw Chi2: {fmt_stats([r['h_raw_chi2'] for r in hist], False)} | Chaos Chi2: {fmt_stats([r['h_chaos_chi2'] for r in hist], False)}\n")
        for r in hist:
            f.write(f"  Hadamard{r['run_idx']:03d} | P(1)={r['h_p1']:.5f} | Z={r['h_monobit_z']:.2f} | Raw_Chi2={r['h_raw_chi2']:.1f} | Raw_SHA256={r['h_raw_sha256']}\n")
    with open(AGG_BENCHMARK_META_FILE, "w", encoding="utf-8") as f:
        f.write(f"AGGREGATED BENCHMARK METADATA ({nr} ROUNDS)\n{'='*84}\nUTC: {now_utc} | Backend: {backend.name} ({ibm_device_name}, Native2Q={NATIVE_2Q_NAME.upper()})\n"
                f"Disagreement: {fmt_stats([r['disagreement_rate'] for r in hist], False)} | ZZ Corr: {fmt_stats([r['zz_correlation'] for r in hist], False)}\n")
        for r in hist:
            f.write(f"  Benchmark{r['run_idx']:03d} | Score={r['health_score']:.5f} ({r['health_status']}) | Dis={r['disagreement_rate']:.5f} | ZZ={r['zz_correlation']:.5f} | Raw_SHA256={r['c_raw_sha256']}\n")
    with open(AGG_EXPERIMENT_META_FILE, "w", encoding="utf-8") as f:
        f.write(f"16Q IBM REAL QPU SUMMARY ({nr} ROUNDS)\n{'='*84}\nUTC: {now_utc} | Backend: {backend.name} | Layout: {phys_layout}\n"
                f"Total Shots: {sum(r['shots'] for r in hist)} | Exec: {fmt_stats([r['qpu_exec_sec'] for r in hist], False, 's')} | Wall: {fmt_stats([r['wall_sec'] for r in hist], False, 's')}\n")
    with open(AGG_XOR_ENTROPY_ERROR_FILE, "w", encoding="utf-8") as f:
        f.write(f"BENCHMARK XOR ENTROPY VS ERROR ({nr} ROUNDS)\n{'='*100}\nUTC: {now_utc} | Backend: {backend.name}\n")
        for r in hist:
            el = " | ".join(f"{k}/8={float(v):.5f}" for k, v in r.get("sp800_norm_estimators", {}).items())
            f.write(f"Round {r['run_idx']:03d} -> Score={r['health_score']:.5f} ({r['health_status']}) | H_max={r['sp800_max_entropy_8bit']:.5f} (H_max/8={r['sp800_norm_max_entropy']:.5f}) | Emp_Err={r['xor_file_error_rate']:.5f} | Calib_Err={r['global_cal_error_est']:.5f}\n  [{el}]\n")
    write_stratified_health_table_txt(hist, AGG_STRATIFIED_TABLE_FILE)
    rids = [r["run_idx"] for r in hist]
    plot_agg_01("aggregated_01_frequency_hadamard", rids, [r["h_zeros"] for r in hist], [r["h_ones"] for r in hist], "Hadamard001..N")
    plot_agg_01("aggregated_01_frequency_benchmark", rids, [r["c_zeros"] for r in hist], [r["c_ones"] for r in hist], "Benchmark001..N")
    plot_agg_xor_ch("aggregated_xor_bit_channels_0_to_7", rids, [r["xor_zeros_per_ch"] for r in hist], [r["xor_ones_per_ch"] for r in hist], selected_pairs)
    plot_agg_trend("aggregated_bell_parity_trend", hist)
    plot_agg_hybrid_chi2_and_r1("aggregated_hybrid_chi2_and_r1", hist)


# Main: execution loop for quantum sampling, chaos expansion, XOR benchmarking, and SP 800-90B evaluation
ni = next_run_idx()
rounds_history = [r for r in json.load(open(HISTORY_STATE_FILE, encoding="utf-8")) if int(r.get("run_idx", 0)) < ni] if os.path.exists(HISTORY_STATE_FILE) else []
if rounds_history:
    update_aggregates(rounds_history)

sampler = SamplerV2(mode=backend) if (MAX_ROUNDS is None or MAX_ROUNDS > 0) else None
completed = 0
while MAX_ROUNDS is None or completed < MAX_ROUNDS:
    ri = next_run_idx()
    ht, bt = f"Hadamard{ri:03d}", f"Benchmark{ri:03d}"
    hd, bd = os.path.join(HADAMARD_ROOT, ht), os.path.join(BENCHMARK_ROOT, bt)
    os.makedirs(hd, exist_ok=True)
    os.makedirs(bd, exist_ok=True)
    hrp, hcp = os.path.join(hd, f"{ht}_raw.bin"), os.path.join(hd, f"{ht}_chaos.bin")
    crp, ccp, xrp = os.path.join(bd, f"{bt}_raw.bin"), os.path.join(bd, f"{bt}_chaos.bin"), os.path.join(bd, f"{bt}_xor_raw.bin")
    r_start, r_cal = datetime.now().isoformat(timespec="seconds"), get_cal_ts()
    pcal = collect_pair_cal(selected_pairs)
    wt0, exec_t, shots, hbuf, cbuf, jc = time.perf_counter(), 0.0, 0, bytearray(), bytearray(), 0

    try:
        # Main: acquire raw Hadamard and CNOT bitstreams from the QPU
        while len(hbuf) < TARGET_BYTES or len(cbuf) < TARGET_BYTES:
            cs = min(effective_shots_per_run, max(TARGET_BYTES - len(hbuf), TARGET_BYTES - len(cbuf)))
            jc += 1
            print(f"{ht}/{bt} Job #{jc} | shots={cs}...")
            te0 = time.perf_counter()
            job = sampler.run([transpiled_qc], shots=cs)
            print(f"  -> Job ID: {job.job_id()}")
            pub_res = job.result()[0]
            exec_t += time.perf_counter() - te0

            h_bits = pub_res.data.m1_hadamard.get_bitstrings()
            c_bits = pub_res.data.m2_cnot.get_bitstrings()
            if not h_bits or len(h_bits) != len(c_bits):
                raise RuntimeError(f"Unexpected SamplerV2 output! len(h)={len(h_bits)}, len(c)={len(c_bits)}")

            actual_shots = len(h_bits)
            ha = np.frombuffer("".join(h_bits).encode("ascii"), dtype=np.uint8).reshape(actual_shots, total_pairs) - 48
            ca = np.frombuffer("".join(c_bits).encode("ascii"), dtype=np.uint8).reshape(actual_shots, total_pairs) - 48
            hbuf.extend(np.packbits(ha, axis=1, bitorder="big").tobytes())
            cbuf.extend(np.packbits(ca, axis=1, bitorder="big").tobytes())
            shots += actual_shots

        # Main: expand raw streams with 4D chaos, compute XOR metrics, and run SP 800-90B health assessment
        hf, cf = bytes(hbuf[:TARGET_BYTES]), bytes(cbuf[:TARGET_BYTES])
        hch, cch = expand_4d_chaos_k7(hf), expand_4d_chaos_k7(cf)
        bx, bm = compute_metrics(hf, cf, selected_pairs)
        for p, d in ((hrp, hf), (hcp, hch), (crp, cf), (ccp, cch), (xrp, bx["xor_bytes"])):
            with open(p, "wb") as f:
                f.write(d)

        sp800 = evaluate_sp800_90b_xor_file(xrp, bx["xor_bytes"])
        xh = evaluate_xor_entropy_health(sp800["max_entropy_8bit"])

        # For experiment: compute uniformity diagnostics, generate plots, and save metadata logs
        gcm = float(np.mean([p["cal_disagreement_est"] for p in pcal])) if pcal else 0.0
        h_c2, h_pv = chi2_uniform(hf); hc_c2, _ = chi2_uniform(hch)
        c_c2, _ = chi2_uniform(cf); cc_c2, _ = chi2_uniform(cch)
        r1_hr, r1_hc, r1_cr, r1_cc = lag1_autocorr(hf), lag1_autocorr(hch), lag1_autocorr(cf), lag1_autocorr(cch)
        save_hadamard_round_plot(os.path.join(hd, f"{ht}_diagnostics"), selected_pairs, hf, hch, bx, h_c2, hc_c2, r1_hr, r1_hc)
        save_benchmark_round_plot(os.path.join(bd, f"{bt}_diagnostics"), pcal, bx, bm, sp800)
        plot_decimal_channel_analysis(os.path.join(hd, f"{ht}_decimal_channel_analysis"), hf, k_sel=7, n_blocks_cap=8192)
        plot_chaotic_evolution_trajectories(os.path.join(hd, f"{ht}_chaotic_evolution_trajectories"), hf, steps=50, delta=1e-12, div_thr=0.1)
        plot_expanded_histogram_and_scatter(os.path.join(hd, f"{ht}_expanded_analysis"), hch)

        wt, hsha, csha = time.perf_counter() - wt0, sha256_file(hrp), sha256_file(crp)
        with open(os.path.join(hd, f"{ht}_metadata.txt"), "w", encoding="utf-8") as f:
            f.write(f"{ht} Metadata\n{'='*84}\nStart: {r_start} | Backend: {backend.name} ({ibm_device_name}) | CalTS: {r_cal}\n"
                    f"Shots: {shots} | Depth: {compile_info['depth']} | 1Q/2Q: {compile_info['count_1q']}/{compile_info['count_2q']}\n"
                    f"P(1)={bx['h_p1']:.6f} | Bias={bx['h_bias']:.6f} | Z={bx['h_monobit_z']:.4f} | Raw chi2={h_c2:.2f} (p={h_pv:.4f}, |r1|={r1_hr:.6f}) | Chaos chi2={hc_c2:.2f} (|r1|={r1_hc:.6f})\n"
                    f"Raw SHA256: {hsha} | Exec: {exec_t:.4f}s | Wall: {wt:.4f}s\n")
            for p in pcal:
                f.write(fmt_q_line("Ctrl", p["ctrl_props"]) + "\n")
        with open(os.path.join(bd, f"{bt}_metadata.txt"), "w", encoding="utf-8") as f:
            f.write(f"{bt} Metadata\n{'='*84}\nStart: {r_start} | Backend: {backend.name} ({ibm_device_name}) | CalTS: {r_cal}\n"
                    f"Counts: {bm['counts']} | Dis={bm['disagreement_rate']:.6f} | ZZ={bm['zz_correlation']:.6f}\n"
                    f"SP 800-90B: {sp800['source']} | Best={sp800['best_estimator']} | H_max={sp800['max_entropy_8bit']:.6f} (H_max/8={sp800['normalized_max_entropy']:.6f})\n"
                    f"Health: {xh['health_score']:.6f} ({xh['status']}) | Emp_Err={bx['xor_file_error_rate']:.6f} | Calib_Est={gcm:.6f}\n"
                    f"Estimators: {sp800['estimators']}\nRaw SHA256: {csha} | Exec: {exec_t:.4f}s | Wall: {wt:.4f}s\n")
            for p in pcal:
                f.write(fmt_q_line("Ctrl", p["ctrl_props"]) + "\n" + fmt_q_line("Tgt ", p["tgt_props"]) + "\n")

        rounds_history.append({
            "run_idx": ri, "shots": shots, "h_raw_sha256": hsha, "c_raw_sha256": csha,
            "qpu_exec_sec": exec_t, "wall_sec": wt,
            "h_zeros": bx["h_zeros"], "h_ones": bx["h_ones"], "h_p1": bx["h_p1"], "h_bias": bx["h_bias"], "h_monobit_z": bx["h_monobit_z"],
            "c_zeros": bx["c_zeros"], "c_ones": bx["c_ones"], "xor_zeros_per_ch": bx["xor_zeros_per_ch"], "xor_ones_per_ch": bx["xor_ones_per_ch"],
            "xor_file_error_rate": bx["xor_file_error_rate"], "global_cal_error_est": gcm,
            "disagreement_rate": bm["disagreement_rate"], "zz_correlation": bm["zz_correlation"],
            "h_raw_chi2": h_c2, "h_chaos_chi2": hc_c2, "r1_h_raw": r1_hr, "r1_h_chaos": r1_hc,
            "c_raw_chi2": c_c2, "c_chaos_chi2": cc_c2, "r1_c_raw": r1_cr, "r1_c_chaos": r1_cc,
            "sp800_max_entropy_8bit": sp800["max_entropy_8bit"], "sp800_norm_max_entropy": sp800["normalized_max_entropy"],
            "sp800_norm_estimators": sp800.get("normalized_estimators", {}),
            "health_score": xh["health_score"], "health_status": xh["status"], "xor_entropy_status": xh["xor_entropy_status"],
        })
        json.dump(rounds_history, open(HISTORY_STATE_FILE, "w", encoding="utf-8"), indent=2)
        update_aggregates(rounds_history)
        completed += 1
        print(f"{ht} & {bt} done | P(1)={bx['h_p1']:.5f} | Dis={bm['disagreement_rate']:.5f} | ZZ={bm['zz_correlation']:.5f} | H_max/8={sp800['normalized_max_entropy']:.5f} | {xh['status']} | Wall={wt:.2f}s")

    except KeyboardInterrupt:
        print(f"\n[CANCELLED] {ht}/{bt} stopped by user, cleaning up incomplete folders...")
        for d in (hd, bd):
            if os.path.exists(d):
                shutil.rmtree(d)
        break
    except Exception as exc:
        print(f"\n[ERROR] {ht}/{bt} interrupted ({exc}), cleaning up incomplete folders...")
        for d in (hd, bd):
            if os.path.exists(d):
                shutil.rmtree(d)
        raise