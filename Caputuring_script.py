"""
Live Network Capture → Feature Extraction → Model Prediction
─────────────────────────────────────────────────────────────
Depends on artifacts saved by data_preprocessing.py:
  processed/scaler.pkl
  processed/label_encoder.pkl
  processed/model.pkl          ← save your trained model here

Requirements:
    pip install scapy pandas numpy scikit-learn joblib python-dotenv
"""

import time
import joblib
import numpy as np
import pandas as pd
from collections import defaultdict
from scapy.all import sniff, IP, IPv6, TCP, UDP
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# 1. LOAD TRAINED ARTIFACTS
# ─────────────────────────────────────────────

ARTIFACTS_DIR = "processed"   # folder produced by data_preprocessing.py
MODEL_PATH    = f"{ARTIFACTS_DIR}/model.pkl"
SCALER_PATH   = f"{ARTIFACTS_DIR}/scaler.pkl"
ENCODER_PATH  = f"{ARTIFACTS_DIR}/label_encoder.pkl"

print("[*] Loading model artifacts...")
model   = joblib.load(MODEL_PATH)
scaler  = joblib.load(SCALER_PATH)
le      = joblib.load(ENCODER_PATH)
print(f"    Classes : {list(le.classes_)}")
print(f"    Model   : {type(model).__name__}\n")

# ─────────────────────────────────────────────
# 2. FEATURE SCHEMA  (must match training order)
# ─────────────────────────────────────────────

REQUIRED_FEATURES = [
    'Flow Duration', 'Flow Bytes/s', 'Flow Packets/s',
    'Total Fwd Packets', 'Total Backward Packets',
    'Total Length of Fwd Packets', 'Total Length of Bwd Packets',
    'Fwd Packet Length Mean', 'Fwd Packet Length Std',
    'Bwd Packet Length Mean', 'Bwd Packet Length Std',
    'Packet Length Mean', 'Packet Length Std', 'Packet Length Variance',
    'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
    'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min',
    'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min',
    'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count',
    'PSH Flag Count', 'ACK Flag Count',
    'Init_Win_bytes_forward', 'Init_Win_bytes_backward',
    'act_data_pkt_fwd', 'Down/Up Ratio',
    'Fwd Header Length', 'Bwd Header Length',
    'Destination Port',
]

# ─────────────────────────────────────────────
# 3. FLOW STATE
# ─────────────────────────────────────────────

flows = defaultdict(lambda: {
    "packets":    [],
    "start_time": None,
    "end_time":   None,
})

FLOW_TIMEOUT = 120   # seconds — flush idle flows

# ─────────────────────────────────────────────
# 4. PACKET PARSING HELPERS
# ─────────────────────────────────────────────

def parse_flags(tcp_flags) -> dict:
    flags = int(tcp_flags)
    return {
        "FIN": int(bool(flags & 0x01)),
        "SYN": int(bool(flags & 0x02)),
        "RST": int(bool(flags & 0x04)),
        "PSH": int(bool(flags & 0x08)),
        "ACK": int(bool(flags & 0x10)),
    }

def resolve_port(port_val) -> int:
    """
    Scapy sometimes returns port as a service name string ('https', 'dns')
    instead of an integer. This resolves it back to an int safely.

    Examples seen in live capture:
      2001:4860:4826:7700:::https  → port 443
      2409:40d1:...:49214          → port 49214 (already int)
    """
    if isinstance(port_val, int):
        return port_val
    # scapy's own lookup table maps name → number
    try:
        from scapy.data import TCP_SERVICES, UDP_SERVICES
        name = str(port_val).lower()
        return TCP_SERVICES.get(name) or UDP_SERVICES.get(name) or 0
    except Exception:
        try:
            return int(port_val)
        except (ValueError, TypeError):
            return 0

def get_ip_layers(packet):
    """
    Return (src_ip, dst_ip) handling both plain Ethernet and
    Dot1Q VLAN-tagged frames (Ether / Dot1Q / IPv6 / UDP ...).
    Returns (None, None) if no IP/IPv6 layer found.
    """
    # scapy's 'in' operator traverses the full layer stack,
    # so Dot1Q in between does not block this check.
    if IP in packet:
        return packet[IP].src, packet[IP].dst
    if IPv6 in packet:
        return packet[IPv6].src, packet[IPv6].dst
    return None, None

def get_flow_key(packet):
    """
    Build a canonical 5-tuple flow key from any packet.

    Handles:
      - Plain IPv4/IPv6
      - VLAN-tagged frames (Ether / Dot1Q / IPv6 / UDP)
      - Scapy named ports ('https' → 443, 'dns' → 53)
      - Safe tuple comparison (all elements are str or int, never mixed)

    Returns (key_tuple, is_forward) or (None, None) to skip the packet.
    """
    src_ip, dst_ip = get_ip_layers(packet)
    if src_ip is None:
        return None, None

    if TCP in packet:
        src_port = resolve_port(packet[TCP].sport)
        dst_port = resolve_port(packet[TCP].dport)
        proto    = "TCP"
    elif UDP in packet:
        src_port = resolve_port(packet[UDP].sport)
        dst_port = resolve_port(packet[UDP].dport)
        proto    = "UDP"
    else:
        return None, None  # ICMP, ARP, etc. — skip

    # Canonical ordering: always put the lexicographically smaller
    # endpoint first so both directions map to the same flow key.
    # Compare as strings to avoid TypeError when mixing IPv4/IPv6.
    ep_a = (str(src_ip), src_port)
    ep_b = (str(dst_ip), dst_port)

    if ep_a <= ep_b:
        return (str(src_ip), str(dst_ip), src_port, dst_port, proto), True
    else:
        return (str(dst_ip), str(src_ip), dst_port, src_port, proto), False

def packet_callback(packet) -> None:
    key, is_fwd = get_flow_key(packet)
    if key is None:
        return

    ts    = float(packet.time)
    proto = key[4]

    if proto == "TCP":
        layer      = packet[TCP]
        size       = len(layer.payload)
        header_len = layer.dataofs * 4 if layer.dataofs else 20
        flags      = parse_flags(layer.flags)
        window     = layer.window
    else:
        layer      = packet[UDP]
        size       = len(layer.payload)
        header_len = 8
        flags      = {"FIN": 0, "SYN": 0, "RST": 0, "PSH": 0, "ACK": 0}
        window     = 0

    flow = flows[key]
    if flow["start_time"] is None:
        flow["start_time"] = ts
    flow["end_time"] = ts
    flow["packets"].append({
        "ts":         ts,
        "size":       size,
        "direction":  "fwd" if is_fwd else "bwd",
        "flags":      flags,
        "header_len": header_len,
        "window":     window,
    })

# ─────────────────────────────────────────────
# 5. FEATURE EXTRACTION
# ─────────────────────────────────────────────

def safe_stats(arr: list) -> tuple:
    if len(arr) == 0:
        return 0.0, 0.0, 0, 0
    return float(np.mean(arr)), float(np.std(arr)), int(np.max(arr)), int(np.min(arr))

def compute_iat(timestamps: list) -> list:
    if len(timestamps) < 2:
        return []
    ts_us = [int(t * 1e6) for t in sorted(timestamps)]
    return [ts_us[i + 1] - ts_us[i] for i in range(len(ts_us) - 1)]

def extract_features(key: tuple, flow: dict) -> dict:
    pkts     = flow["packets"]
    duration = int((flow["end_time"] - flow["start_time"]) * 1e6)
    dst_port = key[3]

    fwd = [p for p in pkts if p["direction"] == "fwd"]
    bwd = [p for p in pkts if p["direction"] == "bwd"]

    fwd_sizes = [p["size"] for p in fwd]
    bwd_sizes = [p["size"] for p in bwd]
    all_sizes = fwd_sizes + bwd_sizes

    fwd_iat  = compute_iat([p["ts"] for p in fwd])
    bwd_iat  = compute_iat([p["ts"] for p in bwd])
    flow_iat = compute_iat([p["ts"] for p in pkts])

    fwd_mean, fwd_std, _, _ = safe_stats(fwd_sizes)
    bwd_mean, bwd_std, _, _ = safe_stats(bwd_sizes)
    pkt_mean, pkt_std, _, _ = safe_stats(all_sizes)
    pkt_var                  = float(np.var(all_sizes)) if all_sizes else 0.0

    fi_mean, fi_std, fi_max, fi_min = safe_stats(flow_iat)
    fw_mean, fw_std, fw_max, fw_min = safe_stats(fwd_iat)
    bw_mean, bw_std, bw_max, bw_min = safe_stats(bwd_iat)

    duration_s   = duration / 1e6
    flow_bytes_s = sum(all_sizes) / duration_s if duration_s > 0 else 0.0
    flow_pkts_s  = len(pkts)      / duration_s if duration_s > 0 else 0.0

    def flag_sum(flag):
        return sum(p["flags"].get(flag, 0) for p in pkts)

    record = {
        'Flow Duration':                duration,
        'Flow Bytes/s':                 flow_bytes_s,
        'Flow Packets/s':               flow_pkts_s,
        'Total Fwd Packets':            len(fwd),
        'Total Backward Packets':       len(bwd),
        'Total Length of Fwd Packets':  sum(fwd_sizes),
        'Total Length of Bwd Packets':  sum(bwd_sizes),
        'Fwd Packet Length Mean':       fwd_mean,
        'Fwd Packet Length Std':        fwd_std,
        'Bwd Packet Length Mean':       bwd_mean,
        'Bwd Packet Length Std':        bwd_std,
        'Packet Length Mean':           pkt_mean,
        'Packet Length Std':            pkt_std,
        'Packet Length Variance':       pkt_var,
        'Flow IAT Mean':                fi_mean,
        'Flow IAT Std':                 fi_std,
        'Flow IAT Max':                 fi_max,
        'Flow IAT Min':                 fi_min,
        'Fwd IAT Mean':                 fw_mean,
        'Fwd IAT Std':                  fw_std,
        'Fwd IAT Max':                  fw_max,
        'Fwd IAT Min':                  fw_min,
        'Bwd IAT Mean':                 bw_mean,
        'Bwd IAT Std':                  bw_std,
        'Bwd IAT Max':                  bw_max,
        'Bwd IAT Min':                  bw_min,
        'FIN Flag Count':               flag_sum("FIN"),
        'SYN Flag Count':               flag_sum("SYN"),
        'RST Flag Count':               flag_sum("RST"),
        'PSH Flag Count':               flag_sum("PSH"),
        'ACK Flag Count':               flag_sum("ACK"),
        'Init_Win_bytes_forward':       fwd[0]["window"] if fwd else 0,
        'Init_Win_bytes_backward':      bwd[0]["window"] if bwd else 0,
        'act_data_pkt_fwd':             sum(1 for p in fwd if p["size"] > 0),
        'Down/Up Ratio':                len(bwd) / len(fwd) if len(fwd) > 0 else 0,
        'Fwd Header Length':            sum(p["header_len"] for p in fwd),
        'Bwd Header Length':            sum(p["header_len"] for p in bwd),
        'Destination Port':             dst_port,
    }

    return {k: record[k] for k in REQUIRED_FEATURES}

# ─────────────────────────────────────────────
# 6. INFERENCE PIPELINE
#    Mirrors the exact transformations from data_preprocessing.py
# ─────────────────────────────────────────────

def preprocess_for_inference(df: pd.DataFrame) -> np.ndarray:
    """
    Apply the same cleaning + scaling used during training.
    The scaler was fit on training data — we only .transform() here.
    """
    # ── 6a. Ensure correct column order ──────────────────────────
    missing = [f for f in REQUIRED_FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"[!] Missing features in captured data: {missing}")
    df = df[REQUIRED_FEATURES].copy()

    # ── 6b. Replace Inf / NaN with 0 ─────────────────────────────
    #   During training, medians were used; at inference time we have
    #   no population median, so 0 is a safe neutral fallback for
    #   live flows (these are typically edge-case single-packet flows).
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    # ── 6c. Cast to float64 (scaler requirement) ──────────────────
    df = df.astype(np.float64)

    # ── 6d. Apply the SAME scaler fitted during training ──────────
    X_scaled = scaler.transform(df)

    return X_scaled


def predict_flows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a raw feature DataFrame (output of flush_flows),
    run preprocessing + model inference and return results.
    """
    if df.empty:
        return pd.DataFrame()

    X = preprocess_for_inference(df)

    # Numeric class indices → human-readable labels
    y_pred_idx    = model.predict(X)
    y_pred_labels = le.inverse_transform(y_pred_idx)

    # Confidence scores (probability of the predicted class)
    if hasattr(model, "predict_proba"):
        proba         = model.predict_proba(X)
        confidence    = proba[np.arange(len(y_pred_idx)), y_pred_idx]
    else:
        confidence = np.ones(len(y_pred_idx))   # not all models support proba

    results = df.copy()
    results["Prediction"]  = y_pred_labels
    results["Confidence"]  = np.round(confidence, 4)
    results["Is_Attack"]   = results["Prediction"] != "BENIGN"

    return results

# ─────────────────────────────────────────────
# 7. FLOW FLUSHING
# ─────────────────────────────────────────────

def flush_flows(force: bool = False) -> pd.DataFrame:
    now = time.time()
    completed_keys = []
    records = []

    for key, flow in flows.items():
        idle       = now - flow["end_time"]
        tcp_closed = False

        if key[4] == "TCP":
            all_flags  = [p["flags"] for p in flow["packets"]]
            tcp_closed = any(f["FIN"] or f["RST"] for f in all_flags)

        if force or idle > FLOW_TIMEOUT or tcp_closed:
            if len(flow["packets"]) >= 2:   # need ≥2 packets for meaningful features
                records.append(extract_features(key, flow))
            completed_keys.append(key)

    for k in completed_keys:
        del flows[k]

    return (
        pd.DataFrame(records, columns=REQUIRED_FEATURES)
        if records
        else pd.DataFrame(columns=REQUIRED_FEATURES)
    )

# ─────────────────────────────────────────────
# 8. ALERT HANDLER
# ─────────────────────────────────────────────

def handle_predictions(results: pd.DataFrame) -> None:
    """Print predictions; flag attacks prominently."""
    if results.empty:
        return

    attacks = results[results["Is_Attack"]]
    benign  = results[~results["Is_Attack"]]

    if not benign.empty:
        print(f"  [OK]  {len(benign):3d} BENIGN flow(s)")

    for _, row in attacks.iterrows():
        print(
            f"  [!!] ATTACK DETECTED — {row['Prediction']:<30s} "
            f"| confidence: {row['Confidence']:.2%} "
            f"| dst_port: {int(row['Destination Port'])}"
        )

    # Optional: persist to CSV for later analysis
    results.to_csv("predictions_log.csv", mode='a',
                   header=not __import__('os').path.exists("predictions_log.csv"),
                   index=False)

# ─────────────────────────────────────────────
# 9. MAIN CAPTURE LOOP
# ─────────────────────────────────────────────

total_flows     = 0
total_attacks   = 0
FLUSH_EVERY_N   = 100   # flush after every N new flow entries

def on_packet(packet) -> None:
    global total_flows, total_attacks

    packet_callback(packet)

    # Flush periodically based on flow table size
    if len(flows) > 0 and len(flows) % FLUSH_EVERY_N == 0:
        raw_df  = flush_flows(force=False)
        results = predict_flows(raw_df)

        if not results.empty:
            n_attacks     = results["Is_Attack"].sum()
            total_flows  += len(results)
            total_attacks += n_attacks
            handle_predictions(results)
            print(
                f"  └─ Running total: {total_flows} flows | "
                f"{total_attacks} attacks detected\n"
            )


print("=" * 60)
print("  Live Capture + Intrusion Detection")
print("  Press Ctrl+C to stop")
print("=" * 60 + "\n")

try:
    sniff(prn=on_packet, store=False)

except KeyboardInterrupt:
    print("\n[!] Capture stopped. Flushing remaining flows...")

# Final flush — force-close all open flows
raw_df  = flush_flows(force=True)
results = predict_flows(raw_df)

if not results.empty:
    total_flows  += len(results)
    total_attacks += results["Is_Attack"].sum()
    handle_predictions(results)

print("\n" + "=" * 60)
print(f"  Session complete")
print(f"  Total flows   : {total_flows}")
print(f"  Total attacks : {total_attacks}")
print(f"  Log saved     : predictions_log.csv")
print("=" * 60)
