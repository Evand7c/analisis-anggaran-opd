"""
Analisis Laporan Realisasi Anggaran OPD
- Python menghitung semua angka (serapan, selisih, peringkat) -> akurat & dapat diaudit
- AI (Claude) hanya dipakai untuk MENYUSUN NARASI dari angka yang sudah dihitung
Jalankan: streamlit run app.py
"""
import io
import os
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Analisis Realisasi Anggaran OPD", layout="wide")


# ----------------------------------------------------------------------
# Fungsi bantu
# ----------------------------------------------------------------------
def to_number(x):
    """Ubah teks angka format Indonesia/Inggris menjadi float."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 0.0
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).strip().replace("Rp", "").replace("rp", "").replace(" ", "")
    if not s or s == "-":
        return 0.0
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):      # 1.234.567,89
            s = s.replace(".", "").replace(",", ".")
        else:                                # 1,234,567.89
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) > 2 or len(parts[-1]) == 3:
            s = s.replace(",", "")           # pemisah ribuan
        else:
            s = s.replace(",", ".")          # desimal
    elif "." in s:
        parts = s.split(".")
        if len(parts) > 2 or len(parts[-1]) == 3:
            s = s.replace(".", "")           # pemisah ribuan
    try:
        v = float(s)
    except ValueError:
        return 0.0
    return -v if neg else v


def rp(x):
    if pd.isna(x):
        return "-"
    return "Rp " + f"{x:,.0f}".replace(",", ".")


def pct(x):
    if pd.isna(x):
        return "-"
    return f"{x:.2f}".replace(".", ",") + "%"


def kategori(s, batas_rendah, batas_tinggi):
    if pd.isna(s):
        return "Tanpa anggaran"
    if s > 100:
        return "Melebihi pagu"
    if s >= batas_tinggi:
        return "Tinggi"
    if s >= batas_rendah:
        return "Sedang"
    return "Rendah"


def hitung(df, c_opd, c_ang, c_real, batas_rendah, batas_tinggi):
    d = df[[c_opd, c_ang, c_real]].copy()
    d.columns = ["OPD", "Anggaran", "Realisasi"]
    d["OPD"] = d["OPD"].astype(str).str.strip()
    d = d[d["OPD"].ne("") & d["OPD"].str.lower().ne("nan")]
    d["Anggaran"] = d["Anggaran"].map(to_number)
    d["Realisasi"] = d["Realisasi"].map(to_number)
    d = d.groupby("OPD", as_index=False)[["Anggaran", "Realisasi"]].sum()
    d["Selisih"] = d["Anggaran"] - d["Realisasi"]          # sisa anggaran
    d["Serapan (%)"] = np.where(
        d["Anggaran"] > 0, d["Realisasi"] / d["Anggaran"] * 100, np.nan
    )
    d["Kategori"] = d["Serapan (%)"].map(lambda s: kategori(s, batas_rendah, batas_tinggi))
    return d.sort_values("Serapan (%)", ascending=False).reset_index(drop=True)


def draf_aturan(d, periode, batas_rendah, batas_tinggi):
    """Draf analisis berbasis aturan (tanpa AI) - selalu tersedia."""
    tot_a, tot_r = d["Anggaran"].sum(), d["Realisasi"].sum()
    tot_s = tot_r / tot_a * 100 if tot_a > 0 else np.nan
    valid = d.dropna(subset=["Serapan (%)"])
    tertinggi = valid.head(3)
    terendah = valid.tail(3).sort_values("Serapan (%)")
    rendah = valid[valid["Serapan (%)"] < batas_rendah]
    lebih = valid[valid["Serapan (%)"] > 100]

    L = []
    L.append(f"DRAF ANALISIS REALISASI ANGGARAN OPD — {periode}\n")
    L.append("1. Ringkasan Umum")
    L.append(
        f"Total pagu anggaran dari {len(d)} OPD sebesar {rp(tot_a)} dengan realisasi "
        f"{rp(tot_r)} (serapan {pct(tot_s)}). Sisa anggaran (selisih) sebesar {rp(tot_a - tot_r)}.\n"
    )
    L.append("2. OPD dengan Serapan Tertinggi")
    for _, r in tertinggi.iterrows():
        L.append(f"- {r['OPD']}: {pct(r['Serapan (%)'])} (realisasi {rp(r['Realisasi'])} dari {rp(r['Anggaran'])})")
    L.append("\n3. OPD dengan Serapan Terendah")
    for _, r in terendah.iterrows():
        L.append(f"- {r['OPD']}: {pct(r['Serapan (%)'])} (sisa anggaran {rp(r['Selisih'])})")
    L.append("\n4. Catatan Perhatian")
    L.append(f"- Jumlah OPD dengan serapan di bawah {batas_rendah}%: {len(rendah)} OPD.")
    if len(lebih):
        L.append(f"- OPD dengan realisasi melebihi pagu (perlu verifikasi data): {', '.join(lebih['OPD'])}.")
    else:
        L.append("- Tidak ditemukan OPD dengan realisasi melebihi pagu.")
    L.append("\n5. Rekomendasi Awal")
    L.append("- Lakukan klarifikasi kepada OPD berserapan rendah mengenai kendala pelaksanaan (kontrak, lelang, administrasi).")
    L.append("- Percepat proses pengadaan dan pencairan pada OPD yang tertinggal.")
    L.append("- Verifikasi data OPD yang realisasinya melebihi pagu atau tanpa anggaran.")
    L.append("\nCatatan: draf ini dihasilkan otomatis dari data yang diunggah; penyebab dan rekomendasi perlu dikonfirmasi oleh pejabat berwenang.")
    return "\n".join(L)


SYSTEM_PROMPT = """Anda adalah analis keuangan daerah yang membantu menyusun draf analisis \
laporan realisasi anggaran Organisasi Perangkat Daerah (OPD) di pemerintah daerah Indonesia.

ATURAN KETAT:
1. Gunakan HANYA angka pada data yang diberikan. Jangan menghitung ulang, mengarang, atau menambah angka.
2. Jangan menyatakan penyebab sebagai fakta. Penyebab rendahnya serapan harus ditulis sebagai \
"dugaan/hal yang perlu dikonfirmasi" karena tidak ada datanya.
3. Gunakan bahasa Indonesia formal, gaya laporan pemerintahan, ringkas dan jelas.
4. Format angka rupiah dengan titik pemisah ribuan (contoh: Rp 1.250.000.000).
5. Struktur: (1) Ringkasan Umum, (2) Capaian Serapan, (3) OPD Serapan Tinggi, (4) OPD Serapan Rendah, \
(5) Dugaan Penyebab yang Perlu Dikonfirmasi, (6) Rekomendasi, (7) Keterbatasan Data.
"""


def draf_ai(d, periode, api_key, model, catatan, batas_rendah, batas_tinggi):
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    tot_a, tot_r = d["Anggaran"].sum(), d["Realisasi"].sum()
    tot_s = tot_r / tot_a * 100 if tot_a > 0 else float("nan")
    data_csv = d.round(2).to_csv(index=False)
    user = (
        f"Periode laporan: {periode}\n"
        f"Ambang kategori: Rendah < {batas_rendah}%, Sedang {batas_rendah}-{batas_tinggi}%, Tinggi >= {batas_tinggi}%\n"
        f"Total anggaran: {rp(tot_a)} | Total realisasi: {rp(tot_r)} | "
        f"Total selisih: {rp(tot_a - tot_r)} | Serapan total: {pct(tot_s)}\n\n"
        f"Data per OPD (CSV, satuan rupiah):\n{data_csv}\n"
        f"Catatan tambahan dari pengguna (opsional): {catatan or '-'}\n\n"
        "Susun draf analisis sesuai struktur yang ditetapkan."
    )
    resp = client.messages.create(
        model=model,
        max_tokens=2500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(b.text for b in resp.content if b.type == "text")


def _prompt_user(d, periode, catatan, batas_rendah, batas_tinggi):
    tot_a, tot_r = d["Anggaran"].sum(), d["Realisasi"].sum()
    tot_s = tot_r / tot_a * 100 if tot_a > 0 else float("nan")
    return (
        f"Periode laporan: {periode}\n"
        f"Ambang kategori: Rendah < {batas_rendah}%, Sedang {batas_rendah}-{batas_tinggi}%, Tinggi >= {batas_tinggi}%\n"
        f"Total anggaran: {rp(tot_a)} | Total realisasi: {rp(tot_r)} | "
        f"Total selisih: {rp(tot_a - tot_r)} | Serapan total: {pct(tot_s)}\n\n"
        f"Data per OPD (CSV, satuan rupiah):\n{d.round(2).to_csv(index=False)}\n"
        f"Catatan tambahan dari pengguna (opsional): {catatan or '-'}\n\n"
        "Susun draf analisis sesuai struktur yang ditetapkan."
    )


def draf_gemini(d, periode, api_key, model, catatan, batas_rendah, batas_tinggi):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=model,
        contents=_prompt_user(d, periode, catatan, batas_rendah, batas_tinggi),
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.3),
    )
    return resp.text or "(AI tidak mengembalikan teks. Coba lagi.)"


def to_excel(d, draf):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        d.to_excel(w, sheet_name="Hasil Hitung", index=False)
        pd.DataFrame({"Draf Analisis": draf.split("\n")}).to_excel(w, sheet_name="Draf Analisis", index=False)
    return buf.getvalue()


# ----------------------------------------------------------------------
# Antarmuka
# ----------------------------------------------------------------------
st.title("📊 Analisis Laporan Realisasi Anggaran OPD")
st.caption("Hitung serapan & selisih secara otomatis, lalu susun draf analisis (aturan baku atau AI).")

with st.sidebar:
    st.header("Pengaturan")
    periode = st.text_input("Periode laporan", f"Tahun Anggaran {date.today().year}")
    batas_rendah = st.slider("Batas serapan RENDAH (%)", 0, 100, 50)
    batas_tinggi = st.slider("Batas serapan TINGGI (%)", 0, 100, 80)
    st.divider()
    st.subheader("AI (opsional)")

    def _secret(name):
        try:
            return st.secrets.get(name, "") or os.environ.get(name, "")
        except Exception:
            return os.environ.get(name, "")

    gem_key = st.text_input(
        "Gemini API Key (GRATIS)",
        type="password",
        value=_secret("GEMINI_API_KEY"),
        help="Dapatkan gratis di aistudio.google.com/apikey",
    )
    gem_model = st.text_input("Model Gemini", "gemini-2.5-flash")
    with st.expander("Claude (berbayar, opsional)"):
        api_key = st.text_input("Anthropic API Key", type="password", value=_secret("ANTHROPIC_API_KEY"))
        model = st.text_input("Model Claude", "claude-sonnet-5-5")

up = st.file_uploader("Unggah laporan realisasi (Excel/CSV)", type=["xlsx", "xls", "csv"])

if up is None:
    st.info("Unggah file dengan kolom minimal: **OPD, Anggaran, Realisasi**. Contoh: `contoh_data.csv`.")
    st.stop()

try:
    if up.name.lower().endswith(".csv"):
        raw = pd.read_csv(up, sep=None, engine="python")
    else:
        xls = pd.ExcelFile(up)
        sheet = st.selectbox("Pilih sheet", xls.sheet_names) if len(xls.sheet_names) > 1 else xls.sheet_names[0]
        raw = xls.parse(sheet)
except Exception as e:
    st.error(f"Gagal membaca file: {e}")
    st.stop()

raw.columns = [str(c).strip() for c in raw.columns]
with st.expander("Pratinjau data mentah", expanded=False):
    st.dataframe(raw.head(20), use_container_width=True)


def tebak(kata):
    for c in raw.columns:
        if any(k in c.lower() for k in kata):
            return raw.columns.get_loc(c)
    return 0


st.subheader("Pemetaan kolom")
c1, c2, c3 = st.columns(3)
col_opd = c1.selectbox("Kolom nama OPD", raw.columns, index=tebak(["opd", "skpd", "perangkat", "unit"]))
col_ang = c2.selectbox("Kolom Anggaran (pagu)", raw.columns, index=tebak(["anggaran", "pagu"]))
col_real = c3.selectbox("Kolom Realisasi", raw.columns, index=tebak(["realisasi"]))

if len({col_opd, col_ang, col_real}) < 3:
    st.warning("Pilih tiga kolom yang berbeda.")
    st.stop()

hasil = hitung(raw, col_opd, col_ang, col_real, batas_rendah, batas_tinggi)

tot_a, tot_r = hasil["Anggaran"].sum(), hasil["Realisasi"].sum()
tot_s = tot_r / tot_a * 100 if tot_a > 0 else np.nan

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Anggaran", rp(tot_a))
m2.metric("Total Realisasi", rp(tot_r))
m3.metric("Total Selisih", rp(tot_a - tot_r))
m4.metric("Serapan Total", pct(tot_s))

st.subheader("Hasil perhitungan per OPD")
st.dataframe(
    hasil,
    use_container_width=True,
    column_config={
        "Anggaran": st.column_config.NumberColumn(format="Rp %d"),
        "Realisasi": st.column_config.NumberColumn(format="Rp %d"),
        "Selisih": st.column_config.NumberColumn(format="Rp %d"),
        "Serapan (%)": st.column_config.ProgressColumn(format="%.2f%%", min_value=0, max_value=100),
    },
)
st.bar_chart(hasil.set_index("OPD")["Serapan (%)"])

anomali = hasil[hasil["Kategori"].isin(["Melebihi pagu", "Tanpa anggaran"])]
if len(anomali):
    st.warning("Perlu verifikasi data (realisasi melebihi pagu / tanpa anggaran): " + ", ".join(anomali["OPD"]))

st.subheader("Draf analisis")
mode = st.radio("Metode penyusunan", ["Berbasis aturan (tanpa AI)", "AI Gemini (gratis)", "AI Claude (berbayar)"], horizontal=True)
catatan = ""
if "AI" in mode:
    catatan = st.text_area("Catatan/konteks tambahan untuk AI (opsional)", placeholder="Contoh: Dinas X sedang ada lelang ulang...")

if st.button("Susun draf analisis", type="primary"):
    with st.spinner("Menyusun draf..."):
        try:
            if mode.startswith("AI Gemini"):
                if not gem_key:
                    st.error("Isi Gemini API Key di sidebar.")
                    st.stop()
                st.session_state["draf"] = draf_gemini(hasil, periode, gem_key, gem_model, catatan, batas_rendah, batas_tinggi)
            elif mode.startswith("AI Claude"):
                if not api_key:
                    st.error("Isi Anthropic API Key di sidebar (di bagian Claude).")
                    st.stop()
                st.session_state["draf"] = draf_ai(hasil, periode, api_key, model, catatan, batas_rendah, batas_tinggi)
            else:
                st.session_state["draf"] = draf_aturan(hasil, periode, batas_rendah, batas_tinggi)
        except Exception as e:
            st.error(f"Gagal menyusun draf: {e}")

if "draf" in st.session_state:
    draf = st.text_area("Edit draf sebelum diunduh", st.session_state["draf"], height=450)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Unduh draf (.txt)", draf, file_name="draf_analisis.txt")
    d2.download_button(
        "⬇️ Unduh hasil + draf (.xlsx)",
        to_excel(hasil, draf),
        file_name="hasil_analisis_anggaran.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
