import json, math, os, re, shutil, subprocess
from datetime import datetime
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

BASE_DIR = "/Users/hog/Desktop/QPU_Projects/BAP_Kurnaz/LTD/GIT/Real_Implementation/IBM"
os.makedirs(BASE_DIR, exist_ok=True)
os.chdir(BASE_DIR)

# Main constants and protocol parameters
IBM_CHANNEL = os.getenv("IBM_CHANNEL", "ibm_quantum_platform")
IBM_BACKEND_NAME = "ibm_fez"
IBM_INSTANCE = os.getenv("IBM_INSTANCE", None)

LOCK_FILE = "locked_ibm_real_qpu_config.json"
SP800_90B_BIN_PATH = "/Users/hog/Desktop/NIST/SP800-90B_EntropyAssessment/cpp/ea_non_iid"
HADAMARD_ROOT, BENCHMARK_ROOT = "Hadamard", "Benchmark"

NUM_ISOLATED_PAIRS, CIRCUIT_QUBITS = 8, 16
SHOTS_PER_RUN = None
TARGET_BYTES, MAX_ROUNDS = 1024 * 1024, 1
CHAOS_A, CHAOS_B, CHAOS_C, CHAOS_D = 3.14, 2.71, 4.12, 3.58
EXPANSION_FACTOR, DECIMAL_SCALE = 4096, 10.0 ** 7
H_THRESHOLDS = [(0.0740, "HEALTHY"), (0.1520, "MODERATE"), (0.3219, "ELEVATED"), (0.4150, "DEGRADED")]


# NIST SP 800-90B entropy evaluation and health tiering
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
                    "normalized_max_entropy": h_max / 8.0, "estimators": est}
    arr = np.frombuffer(xor_bytes, dtype=np.uint8)
    n, p_max = int(arr.size), float(np.max(np.bincount(arr, minlength=256))) / max(int(arr.size), 1)
    p_u = min(1.0, p_max + 2.5758293035489004 * math.sqrt(max(p_max * (1.0 - p_max), 0.0) / max(n - 1, 1)))
    h_mcv = round(min(8.0, max(0.0, -math.log2(p_u) if p_u > 0.0 else 8.0)), 6)
    return {"source": "Python-Fallback-SP800-90B-NonIID", "best_estimator": "MCV", "max_entropy_8bit": h_mcv,
            "normalized_max_entropy": h_mcv / 8.0, "estimators": {"MCV": h_mcv}}


# Maps normalized 8-bit XOR min-entropy to a discrete QPU health status label.
def evaluate_xor_entropy_health(entropy_8bit):
    h = max(0.0, min(8.0, float(entropy_8bit)))
    h_norm = h / 8.0
    status = next((s for thr, s in H_THRESHOLDS if h_norm <= thr), "CRITICAL")
    return {"health_score": round(h_norm, 6), "status": status, "xor_entropy_8bit": round(h, 6),
            "xor_entropy_norm": round(h_norm, 6), "xor_entropy_status": status}


# IBM backend initialization and qubit pair selection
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
    return hw, IBM_BACKEND_NAME, lock


backend, ibm_device_name, existing_lock = init_real_ibm_backend()
cmap = backend.coupling_map
_hw_cfg = backend.configuration() if hasattr(backend, "configuration") else None
_backend_max_shots = getattr(_hw_cfg, "max_shots", None) or getattr(backend, "max_shots", None)
if SHOTS_PER_RUN is None:
    effective_shots_per_run = int(_backend_max_shots) if _backend_max_shots else 100000
else:
    effective_shots_per_run = min(SHOTS_PER_RUN, int(_backend_max_shots)) if _backend_max_shots else SHOTS_PER_RUN
print(f"Real IBM QPU: {backend.name} ({ibm_device_name}) | Max Shots/Job: {_backend_max_shots} | Effective Shots/Job: {effective_shots_per_run} | SP800-90B: {find_ea_bin() or 'Fallback'}")


# 4D chaotic map expansion and XOR/Bell benchmarking metrics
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


# Computes Hadamard P(1), XOR byte stream, Bell-state disagreement, and ZZ correlation metrics.
def compute_metrics(h_raw, c_raw):
    ha, ca = np.frombuffer(h_raw, dtype=np.uint8), np.frombuffer(c_raw, dtype=np.uint8)
    nb = min(ha.size, ca.size)
    hm = np.unpackbits(ha[:nb], bitorder="big").reshape(nb, 8)
    cm = np.unpackbits(ca[:nb], bitorder="big").reshape(nb, 8)
    xa = np.bitwise_xor(ha[:nb], ca[:nb])
    xm = np.unpackbits(xa, bitorder="big").reshape(nb, 8)
    h1, hb = int(np.sum(hm)), int(hm.size)
    tot = np.bincount(((hm << 1) | cm).ravel(), minlength=4)
    g = int(np.sum(tot)) or 1
    p00, p01, p10, p11 = [int(v) / g for v in tot]
    hp1 = h1 / hb if hb else 0.0
    bx = {"xor_bytes": xa.tobytes(), "xor_file_error_rate": int(np.sum(xm)) / int(xm.size) if xm.size else 0.0, "h_p1": hp1}
    bm = {"disagreement_rate": p01 + p10, "zz_correlation": (p00 + p11) - (p01 + p10)}
    return bx, bm


# Qubit layout locking and Hadamard/CNOT circuit transpilation
os.makedirs(HADAMARD_ROOT, exist_ok=True)
os.makedirs(BENCHMARK_ROOT, exist_ok=True)
if existing_lock and existing_lock.get("backend_name") == backend.name and existing_lock.get("ibm_device") == ibm_device_name and len(existing_lock.get("selected_pairs", [])) == NUM_ISOLATED_PAIRS:
    selected_pairs = [(int(p[0]), int(p[1])) for p in existing_lock["selected_pairs"]]
else:
    selected_pairs = _find_isolated_pairs(cmap, NUM_ISOLATED_PAIRS)
    if len(selected_pairs) < NUM_ISOLATED_PAIRS:
        raise ValueError(f"Found only {len(selected_pairs)} isolated pairs on {ibm_device_name}.")
    json.dump({"backend_name": backend.name, "ibm_device": ibm_device_name,
               "num_qubits": int(backend.num_qubits), "circuit_qubits": CIRCUIT_QUBITS,
               "selected_pairs": [[c, t] for c, t in selected_pairs],
               "selected_pairs_qb": [[f"Q{c}", f"Q{t}"] for c, t in selected_pairs],
               "pinned_at": datetime.now().isoformat(timespec="seconds")}, open(LOCK_FILE, "w", encoding="utf-8"), indent=2)

total_pairs = len(selected_pairs)
phys_layout = [q for p in selected_pairs for q in p]

qr = QuantumRegister(CIRCUIT_QUBITS, "q")
m1 = ClassicalRegister(total_pairs, "m1_hadamard")
m2 = ClassicalRegister(total_pairs, "m2_cnot")
qc = QuantumCircuit(qr, m1, m2)
for i in range(total_pairs):
    qc.h(qr[2 * i])
    qc.cx(qr[2 * i], qr[2 * i + 1])
    qc.barrier(qr[2 * i], qr[2 * i + 1])
    qc.measure(qr[2 * i], m1[i])
    qc.measure(qr[2 * i + 1], m2[i])

transpiled_qc = transpile(qc, backend=backend, initial_layout=phys_layout, optimization_level=1)
ops = {k: int(v) for k, v in dict(transpiled_qc.count_ops()).items() if k not in {"barrier", "delay"}}
if ops.get("swap", 0) > 0:
    raise RuntimeError(f"Unexpected SWAP gate inserted! ops={ops} | layout={phys_layout}")


# Finds the next unused sequential run index across Hadamard and Benchmark folders.
def next_run_idx():
    i = 1
    while os.path.exists(os.path.join(HADAMARD_ROOT, f"Hadamard{i:03d}")) or os.path.exists(os.path.join(BENCHMARK_ROOT, f"Benchmark{i:03d}")):
        i += 1
    return i


# Main execution loop for quantum sampling, chaos expansion, XOR benchmarking, and SP 800-90B evaluation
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
    hbuf, cbuf, jc = bytearray(), bytearray(), 0

    try:
        # Acquire raw Hadamard and CNOT bitstreams from the QPU.
        while len(hbuf) < TARGET_BYTES or len(cbuf) < TARGET_BYTES:
            cs = min(effective_shots_per_run, max(TARGET_BYTES - len(hbuf), TARGET_BYTES - len(cbuf)))
            jc += 1
            print(f"{ht}/{bt} Job #{jc} | shots={cs}...")
            job = sampler.run([transpiled_qc], shots=cs)
            print(f"  -> Job ID: {job.job_id()}")
            pub_res = job.result()[0]

            h_bits = pub_res.data.m1_hadamard.get_bitstrings()
            c_bits = pub_res.data.m2_cnot.get_bitstrings()
            if not h_bits or len(h_bits) != len(c_bits):
                raise RuntimeError(f"Unexpected SamplerV2 output! len(h)={len(h_bits)}, len(c)={len(c_bits)}")

            actual_shots = len(h_bits)
            ha = np.frombuffer("".join(h_bits).encode("ascii"), dtype=np.uint8).reshape(actual_shots, total_pairs) - 48
            ca = np.frombuffer("".join(c_bits).encode("ascii"), dtype=np.uint8).reshape(actual_shots, total_pairs) - 48
            hbuf.extend(np.packbits(ha, axis=1, bitorder="big").tobytes())
            cbuf.extend(np.packbits(ca, axis=1, bitorder="big").tobytes())

        # Expand raw streams with 4D chaos, compute XOR metrics, save binaries, and evaluate SP 800-90B health.
        hf, cf = bytes(hbuf[:TARGET_BYTES]), bytes(cbuf[:TARGET_BYTES])
        hch, cch = expand_4d_chaos_k7(hf), expand_4d_chaos_k7(cf)
        bx, bm = compute_metrics(hf, cf)
        for p, d in ((hrp, hf), (hcp, hch), (crp, cf), (ccp, cch), (xrp, bx["xor_bytes"])):
            with open(p, "wb") as f:
                f.write(d)

        sp800 = evaluate_sp800_90b_xor_file(xrp, bx["xor_bytes"])
        xh = evaluate_xor_entropy_health(sp800["max_entropy_8bit"])
        completed += 1
        print(f"{ht} & {bt} done | P(1)={bx['h_p1']:.5f} | Dis={bm['disagreement_rate']:.5f} | ZZ={bm['zz_correlation']:.5f} | H_max/8={sp800['normalized_max_entropy']:.5f} | {xh['status']}")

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