# lml.import streamlit as st
import numpy as np
import pandas as pd
import wfdb
import os
import zipfile
import tempfile
from scipy.signal import butter, filtfilt, find_peaks, welch
import plotly.graph_objects as go

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="ECG + HRV Analysis Dashboard",
    layout="wide"
)

# =========================
# DARK PROFESSIONAL UI (FIXED TEXT VISIBILITY)
# =========================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f1216, #121820);
    color: #ffffff;
    font-family: Arial;
}

h1, h2, h3, h4, h5, p, span, div {
    color: #ffffff !important;
}

.block-container {
    padding-top: 2rem;
}

.card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(0,255,255,0.25);
    padding: 16px;
    border-radius: 14px;
    box-shadow: 0 0 15px rgba(0,255,255,0.08);
    margin-bottom: 10px;
}

.title {
    text-align: center;
    font-size: 30px;
    font-weight: bold;
    color: #00e5ff !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title'>ECG + HRV Analysis Dashboard</div>", unsafe_allow_html=True)

# =========================
# SIDEBAR - FILE INPUT MODE
# =========================
file_mode = st.sidebar.radio(
    "Select Input Type",
    ["CSV/TXT", "DAT + HEA", "ZIP"]
)

uploaded_csv = None
uploaded_dat = None
uploaded_hea = None
uploaded_zip = None
fs_input = st.sidebar.number_input("Sampling Rate", 50, 2000, 250)

if file_mode == "CSV/TXT":
    uploaded_csv = st.sidebar.file_uploader("Upload CSV/TXT", type=["csv", "txt"])

elif file_mode == "DAT + HEA":
    uploaded_dat = st.sidebar.file_uploader("Upload .dat", type=["dat"])
    uploaded_hea = st.sidebar.file_uploader("Upload .hea", type=["hea"])

elif file_mode == "ZIP":
    uploaded_zip = st.sidebar.file_uploader("Upload ZIP", type=["zip"])


start = st.sidebar.button("🚀 Start Analysis")

# =========================
# LOAD DAT + HEA (FIXED WFDB ERROR)
# =========================
def load_dat_hea(dat_file, hea_file):
    if dat_file is None or hea_file is None:
        return None, None

    temp_dir = tempfile.mkdtemp()

    dat_path = os.path.join(temp_dir, dat_file.name)
    hea_path = os.path.join(temp_dir, hea_file.name)

    with open(dat_path, "wb") as f:
        f.write(dat_file.getbuffer())

    with open(hea_path, "wb") as f:
        f.write(hea_file.getbuffer())

    try:
        record_name = os.path.splitext(hea_file.name)[0]
        record_path = os.path.join(temp_dir, record_name)

        record = wfdb.rdrecord(record_path)

        ecg = record.p_signal[:, 0]
        fs = record.fs

        return ecg, fs

    except Exception as e:
        st.error(f"WFDB Error: {e}")
        return None, None

# =========================
# LOAD ZIP
# =========================
def load_zip(file):
    temp_dir = tempfile.mkdtemp()
    zip_path = os.path.join(temp_dir, "data.zip")

    with open(zip_path, "wb") as f:
        f.write(file.getbuffer())

    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(temp_dir)

    for f in os.listdir(temp_dir):
        if f.endswith(".hea"):
            record_path = os.path.join(temp_dir, f.replace(".hea", ""))
            record = wfdb.rdrecord(record_path)
            return record.p_signal[:, 0], record.fs

    return None, None

# =========================
# LOAD CSV/TXT
# =========================
def load_csv(file):
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
        return df.iloc[:, 0].values, fs_input
    else:
        return np.loadtxt(file), fs_input

# =========================
# FILTER
# =========================
def bandpass(ecg, fs):
    ecg = ecg - np.mean(ecg)
    b, a = butter(3, [0.5/(fs/2), 40/(fs/2)], btype="band")
    return filtfilt(b, a, ecg)

# =========================
# R PEAK DETECTION
# =========================
def detect_r(ecg, fs):
    sq = ecg ** 2
    win = int(0.12 * fs)
    mwa = np.convolve(sq, np.ones(win)/win, mode="same")

    peaks, _ = find_peaks(mwa, distance=int(0.25*fs))
    return peaks

# =========================
# RUN
# =========================
if start:

    # -------- LOAD SIGNAL --------
    if file_mode == "CSV/TXT":
        ecg, fs = load_csv(uploaded_csv)

    elif file_mode == "DAT + HEA":
        ecg, fs = load_dat_hea(uploaded_dat, uploaded_hea)

    elif file_mode == "ZIP":
        ecg, fs = load_zip(uploaded_zip)

    if ecg is None:
        st.error("No valid ECG loaded")
        st.stop()

    # -------- PROCESS --------
    filtered = bandpass(ecg, fs)
    rpeaks = detect_r(filtered, fs)

    rr = np.diff(rpeaks) / fs

    hr = 60 / np.mean(rr)
    sdnn = np.std(rr) * 1000
    rmssd = np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000

    # =========================
    # TABS
    # =========================
    tab1, tab2, tab3 = st.tabs(["Signals", "HRV Metrics", "Interpretation"])

    # =========================
    # TAB 1 - SIGNALS
    # =========================
    with tab1:

        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(y=ecg, name="Raw ECG"))
        fig1.update_layout(template="plotly_dark", title="Raw ECG", height=300)
        st.plotly_chart(fig1, use_container_width=True)

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(y=filtered, name="Filtered ECG", line=dict(color="cyan")))
        fig2.add_trace(go.Scatter(x=rpeaks, y=filtered[rpeaks],
                                  mode="markers", marker=dict(color="red", size=6)))
        fig2.update_layout(template="plotly_dark", title="Filtered ECG + R Peaks", height=300)
        st.plotly_chart(fig2, use_container_width=True)

        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(y=rr, name="RR Intervals", line=dict(color="yellow")))
        fig3.update_layout(template="plotly_dark", title="RR Intervals", height=300)
        st.plotly_chart(fig3, use_container_width=True)

    # =========================
    # TAB 2 - HRV
    # =========================
    with tab2:

        st.markdown("### Time Domain Metrics")

        df = pd.DataFrame({
            "Metric": ["Heart Rate", "SDNN", "RMSSD"],
            "Value": [hr, sdnn, rmssd]
        })

        st.dataframe(df)

        fig = go.Figure()
        fig.add_bar(x=df["Metric"], y=df["Value"])
        fig.update_layout(template="plotly_dark", title="HRV Metrics", height=400)

        st.plotly_chart(fig, use_container_width=True)

        # Frequency domain
        f, pxx = welch(rr)

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=f, y=pxx, line=dict(color="white")))
        fig2.update_layout(template="plotly_dark", title="PSD (Frequency Domain)", height=400)

        st.plotly_chart(fig2, use_container_width=True)

    # =========================
    # TAB 3 - INTERPRETATION
    # =========================
    with tab3:

        if sdnn > 50:
            state = "🟢 Healthy Autonomic Balance"
        elif hr > 100:
            state = "🔴 Sympathetic Dominance (Stress)"
        else:
            state = "🟡 Mild Variation"

        st.markdown(f"""
        <div class="card">
        <h3>Clinical Interpretation</h3>

        Heart Rate: {hr:.2f} BPM<br>
        SDNN: {sdnn:.2f} ms<br>
        RMSSD: {rmssd:.2f} ms<br><br>

        <b>Status:</b> {state}<br><br>

        <b>Meaning:</b><br>
        - High HR → stress response<br>
        - High HRV → good cardiovascular flexibility<br>
        - Low HRV → fatigue or autonomic imbalance
        </div>
        """, unsafe_allow_html=True)

else:
    st.info("Upload ECG file and click START ANALYSIS")
