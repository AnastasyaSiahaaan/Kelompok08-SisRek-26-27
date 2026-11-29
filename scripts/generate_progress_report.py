"""
Generate Progress Report CP3 sebagai PDF.
Jalankan: python scripts/generate_progress_report.py
Output: CP/progress_report_cp3.pdf
"""

from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.lib.enums import TA_CENTER

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = BASE_DIR / "CP" / "progress_report_cp3.pdf"

# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
styles = getSampleStyleSheet()
BLUE  = colors.HexColor("#00467F")
WHITE = colors.white
GRAY  = colors.HexColor("#F0F0F0")
GREEN = colors.HexColor("#d4edda")

title_style = ParagraphStyle("Title", parent=styles["Normal"],
    fontSize=16, fontName="Helvetica-Bold",
    textColor=BLUE, alignment=TA_CENTER, spaceAfter=4)
subtitle_style = ParagraphStyle("Subtitle", parent=styles["Normal"],
    fontSize=10, alignment=TA_CENTER, spaceAfter=2)
section_style = ParagraphStyle("Section", parent=styles["Normal"],
    fontSize=12, fontName="Helvetica-Bold",
    textColor=BLUE, spaceBefore=12, spaceAfter=4)
body_style = ParagraphStyle("Body", parent=styles["Normal"],
    fontSize=9, spaceAfter=4, leading=13)
bullet_style = ParagraphStyle("Bullet", parent=styles["Normal"],
    fontSize=9, spaceAfter=2, leading=13, leftIndent=12)
bold_style = ParagraphStyle("Bold", parent=styles["Normal"],
    fontSize=9, fontName="Helvetica-Bold", spaceAfter=2)

BASE_TABLE = TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), BLUE),
    ("TEXTCOLOR",  (0, 0), (-1, 0), WHITE),
    ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
    ("FONTSIZE",   (0, 0), (-1, -1), 8),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, GRAY]),
    ("GRID",       (0, 0), (-1, -1), 0.4, colors.grey),
    ("VALIGN",     (0, 0), (-1, -1), "MIDDLE"),
    ("TOPPADDING",    (0, 0), (-1, -1), 4),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ("LEFTPADDING",   (0, 0), (-1, -1), 6),
])

def sec(title):
    return [Paragraph(title, section_style),
            HRFlowable(width="100%", thickness=1, color=BLUE, spaceAfter=4)]

def b(text):   return Paragraph(text, body_style)
def bl(text):  return Paragraph(f"• {text}", bullet_style)
def bo(text):  return Paragraph(text, bold_style)
def sp(h=4):   return Spacer(1, h)

def tbl(data, widths=None, extra_style=None):
    t = Table(data, colWidths=widths, repeatRows=1)
    s = TableStyle(BASE_TABLE._cmds[:])
    if extra_style:
        for cmd in extra_style:
            s.add(*cmd)
    t.setStyle(s)
    return t

def mkp(text):
    return Paragraph(text, body_style)

# ---------------------------------------------------------------------------
# Konten
# ---------------------------------------------------------------------------
story = []

# Header
story += [
    Paragraph("Progress Report CP3 — Desain Eksperimen", title_style),
    Paragraph("Kelompok 08 &nbsp;|&nbsp; 12S4054 Sistem Rekomendasi &nbsp;|&nbsp; Institut Teknologi Del", subtitle_style),
    Paragraph("Semester Gasal 2026/2027 &nbsp;|&nbsp; Deadline: 7 November 2026", subtitle_style),
    HRFlowable(width="100%", thickness=1.5, color=BLUE, spaceAfter=8),
]

# 1. Ringkasan
story += sec("1. Ringkasan Pengerjaan CP3")
story += [
    b("CP3 menetapkan desain eksperimen lengkap sebelum eksperimen validasi skala penuh dimulai. "
      "Protokol evaluasi warm-start, candidate set, leakage rules, hyperparameter search space, "
      "dan experiment matrix telah ditetapkan, dikodekan, dan dijalankan."),
    b("<b>Track:</b> A — Sparsitas Riwayat User."),
    b("<b>RQ:</b> Bagaimana jumlah interaksi user memengaruhi performa collaborative, "
      "content-based, dan hybrid recommendation?"),
    b("<b>Metrik utama:</b> NDCG@10 (tie-breaker: Recall@10). "
      "Metrik pendukung: HitRate@10, MRR@10."),
    sp(),
]

# 2. Komponen Dikerjakan
story += sec("2. Komponen yang Dikerjakan")
story += [
    tbl([
        ["No", "Komponen CP3", "Status", "File/Evidence"],
        ["1",  "Protokol evaluasi warm-start",        "✅ Selesai", "baseline_common.py"],
        ["2",  "Candidate set & metrik wajib",         "✅ Selesai", "baseline_common.py"],
        ["3",  "Evaluable users & leakage rules",      "✅ Selesai", "baseline_common.py"],
        ["4",  "Hyperparameter search space",          "✅ Selesai", "src/config.py"],
        ["5",  "Experiment matrix (E1–E5)",            "✅ Selesai", "results/experiment_matrix.csv"],
        ["6",  "Random seed & config terpusat",        "✅ Selesai", "src/config.py"],
        ["7",  "Experiment logging per run",           "✅ Selesai", "src/experiment_log.py"],
        ["8",  "Skrip tuning otomatis (6 model)",      "✅ Selesai", "src/tune_hyperparameters.py"],
        ["9",  "Update baseline ke config.py",         "✅ Selesai", "mf/tfidf/hybrid_baseline.py"],
        ["10", "Jalankan tuning — semua 6 model",      "✅ Selesai", "results/experiment_log.csv"],
        ["11", "Progress Report PDF",                  "✅ Selesai", "CP/progress_report_cp3.pdf"],
        ["12", "Update Overleaf (Experimental Setup)", "✅ Selesai", "CP/progress_report_cp3.md"],
    ], widths=[0.7*cm, 6*cm, 2.5*cm, 5*cm]),
    sp(),
]

# 3. Protokol Evaluasi
story += sec("3. Protokol Evaluasi (Warm-Start)")
story += [
    tbl([
        ["Komponen", "Nilai"],
        ["Data split",        "Official temporal split; tidak di-reshuffle"],
        ["Training",          "427.957 interaksi"],
        ["Validation (warm)", "30.360 interaksi"],
        ["Test",              "42.595 (tidak digunakan sebelum W13)"],
        ["Evaluable users",   "11.659 dari evaluable_users_validation_warm.csv"],
        ["Candidate universe","22.753 item (sama untuk semua model)"],
        ["Ranking per user",  "Top-10"],
        ["Metrik utama",      "NDCG@10 (tie-breaker: Recall@10)"],
        ["Metrik pendukung",  "HitRate@10, MRR@10"],
        ["Item relevan",      "Rating validation >= 4"],
        ["Seen-item masking", "Item training dikeluarkan dari kandidat tiap user"],
        ["Tuning",            "Hanya validation; test tidak diakses"],
    ], widths=[5.5*cm, 11*cm]),
    sp(),
]

# 4. Leakage Rules
story += sec("4. Leakage Rules")
story += [
    bl("Model dilatih eksklusif dari data training; validation dan test tidak masuk training."),
    bl("Official temporal split tidak diacak ulang."),
    bl("User profile dari training saja. Field average_rating dan rating_number tidak digunakan."),
    bl("Candidate protocol identik untuk semua model."),
    bl("Hyperparameter tuning hanya menggunakan validation. Test tidak diakses sebelum W13."),
    sp(),
]

# 5. Search Space
story += sec("5. Hyperparameter Search Space")
story += [
    b("Metrik seleksi: <b>NDCG@10 tertinggi</b>; Recall@10 sebagai tie-breaker. "
      "Semua search space dikodekan di src/config.py."),
    sp(4),
    tbl([
        ["Model", "Parameter", "Search Space", "Config Terpilih"],
        ["Popularity",           "—",                "Tidak ada tuning",   "Tetap"],
        ["Matrix Factorization", "n_components",     "{8,16,32,64,128}",   "32"],
        ["TF-IDF CBF",           "max_features",     "{50k, 100k}",        "100.000"],
        ["Hybrid Klasik",        "alpha (bobot MF)", "{0.1,...,0.9}",      "0.5"],
        ["Item-kNN",             "shrinkage",        "{100,300,500,1k,2k}","2000"],
        ["Pop Recency",          "window_days",      "{30,60,90,180,365}", "180 hari"],
        ["Hybrid Baru",          "w_knn,w_cbf,w_pop","sum=1.0 (14 combo)","0.6, 0.2, 0.2"],
    ], widths=[3.5*cm, 3.5*cm, 4*cm, 4.5*cm]),
    sp(4),
    b("Parameter tetap: random_state=42, n_iter=7 (MF), ngram_range=(1,2), min_df=2 (TF-IDF), "
      "normalisasi min-max per user (Hybrid). Hybrid Baru hanya menguji kombinasi bobot yang "
      "berjumlah tepat 1.0."),
    sp(),
]

# 6. Experiment Matrix
story += sec("6. Experiment Matrix (E1–E5)")
story += [
    tbl([
        ["ID", "Model/Variant", "Tujuan", "Metrik"],
        ["E1",     "Popularity",              "Baseline bersama",                        "R@10, N@10"],
        ["E2a–e",  "MF (n=8/16/32/64/128)",   "Tuning collaborative baseline",           "R@10, N@10"],
        ["E3a–b",  "TF-IDF CBF (50k/100k)",   "Tuning content-based baseline",           "R@10, N@10"],
        ["E4a–i",  "Hybrid (α=0.1..0.9)",     "Tuning hybrid klasik",                   "R@10, N@10"],
        ["E5a–e",  "Item-kNN (shrinkage)",     "Tuning collaborative item-based",        "R@10, N@10"],
        ["E6a–e",  "Pop Recency (window)",     "Tuning popularity temporal",             "R@10, N@10"],
        ["E7a–n",  "Hybrid Baru (14 combo)",   "Tuning 3-way fusion; bobot sum=1.0",     "R@10, N@10"],
        ["E8",     "Track-A Analysis",         "Analisis per activity group (Low/Med/High)", "N@10, R@10 per group"],
    ], widths=[1.5*cm, 4*cm, 6*cm, 4*cm]),
    sp(),
]

# 7. Hasil Tuning Lengkap
story += sec("7. Hasil Tuning Hyperparameter (Semua Model)")
story += [
    b("Tuning dijalankan via <b>src/tune_hyperparameters.py</b> pada warm-validation set. "
      "Total <b>40 kombinasi</b> diuji. Setiap run dicatat ke results/experiment_log.csv "
      "dengan run ID, timestamp, git commit, parameter, dan metrik. "
      "Konfigurasi terpilih ditandai hijau."),
    sp(4),
]

# Sub-tabel per model
bo("MF (TruncatedSVD) — n_components")
mf_data = [
    ["n_components", "Recall@10", "NDCG@10", "Status"],
    ["8",   "0.0118", "0.0076", ""],
    ["16",  "0.0121", "0.0074", ""],
    ["32",  "0.0131", "0.0081", "✅ TERPILIH"],
    ["64",  "0.0119", "0.0074", ""],
    ["128", "0.0108", "0.0068", ""],
]
mf_style = [("BACKGROUND", (0, 3), (-1, 3), GREEN), ("FONTNAME", (0, 3), (-1, 3), "Helvetica-Bold")]
story += [tbl(mf_data, widths=[4*cm,3*cm,3*cm,5.5*cm], extra_style=mf_style), sp(6)]

bo("TF-IDF CBF — max_features")
tfidf_data = [
    ["max_features", "Recall@10", "NDCG@10", "Status"],
    ["50.000",  "0.0122", "0.0071", ""],
    ["100.000", "0.0126", "0.0073", "✅ TERPILIH"],
]
tfidf_style = [("BACKGROUND", (0, 2), (-1, 2), GREEN), ("FONTNAME", (0, 2), (-1, 2), "Helvetica-Bold")]
story += [tbl(tfidf_data, widths=[4*cm,3*cm,3*cm,5.5*cm], extra_style=tfidf_style), sp(6)]

bo("Hybrid Klasik (MF + CBF) — alpha")
hybrid_data = [
    ["alpha", "Recall@10", "NDCG@10", "Status"],
    ["0.1", "0.0124", "0.0073", ""], ["0.2", "0.0129", "0.0075", ""],
    ["0.3", "0.0139", "0.0082", ""], ["0.4", "0.0141", "0.0089", ""],
    ["0.5", "0.0146", "0.0092", "✅ TERPILIH"],
    ["0.6", "0.0149", "0.0089", ""], ["0.7", "0.0144", "0.0086", ""],
    ["0.8", "0.0141", "0.0084", ""], ["0.9", "0.0138", "0.0082", ""],
]
hybrid_style = [("BACKGROUND", (0, 5), (-1, 5), GREEN), ("FONTNAME", (0, 5), (-1, 5), "Helvetica-Bold")]
story += [tbl(hybrid_data, widths=[2.5*cm,3*cm,3*cm,7*cm], extra_style=hybrid_style), sp(6)]

bo("Item-kNN — shrinkage")
knn_data = [
    ["shrinkage", "Recall@10", "NDCG@10", "Status"],
    ["100",  "0.0188", "0.0124", ""],
    ["300",  "0.0199", "0.0130", ""],
    ["500",  "0.0199", "0.0131", ""],
    ["1000", "0.0195", "0.0131", ""],
    ["2000", "0.0195", "0.0132", "✅ TERPILIH"],
]
knn_style = [("BACKGROUND", (0, 5), (-1, 5), GREEN), ("FONTNAME", (0, 5), (-1, 5), "Helvetica-Bold")]
story += [tbl(knn_data, widths=[3*cm,3*cm,3*cm,6.5*cm], extra_style=knn_style), sp(6)]

bo("Popularity Recency — window_days")
pop_data = [
    ["window_days", "Recall@10", "NDCG@10", "Status"],
    ["30",  "0.0188", "0.0102", ""],
    ["60",  "0.0209", "0.0117", ""],
    ["90",  "0.0207", "0.0122", ""],
    ["180", "0.0217", "0.0129", "✅ TERPILIH"],
    ["365", "0.0204", "0.0125", ""],
]
pop_style = [("BACKGROUND", (0, 4), (-1, 4), GREEN), ("FONTNAME", (0, 4), (-1, 4), "Helvetica-Bold")]
story += [tbl(pop_data, widths=[3*cm,3*cm,3*cm,6.5*cm], extra_style=pop_style), sp(6)]

bo("Hybrid Baru (kNN + CBF + Pop6M) — top 5 kombinasi valid (sum=1.0)")
hn_data = [
    ["w_kNN", "w_CBF", "w_Pop", "Recall@10", "NDCG@10", "Status"],
    ["0.6", "0.2", "0.2", "0.0279", "0.0165", "✅ TERPILIH"],
    ["0.5", "0.2", "0.3", "0.0268", "0.0154", ""],
    ["0.5", "0.3", "0.2", "0.0262", "0.0155", ""],
    ["0.7", "0.1", "0.2", "0.0262", "0.0156", ""],
    ["0.4", "0.3", "0.3", "0.0252", "0.0151", ""],
]
hn_style = [("BACKGROUND", (0, 1), (-1, 1), GREEN), ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold")]
story += [tbl(hn_data, widths=[2*cm,2*cm,2*cm,2.5*cm,2.5*cm,4.5*cm], extra_style=hn_style), sp(6)]

# 8. Konfigurasi Final Terpilih
story += sec("8. Konfigurasi Final Terpilih (akan digunakan untuk eksperimen resmi)")
story += [
    tbl([
        ["Model", "Parameter Terpilih", "Recall@10", "NDCG@10"],
        ["Popularity",           "—",                           "0.0135", "0.0092"],
        ["Matrix Factorization", "n_components=32",             "0.0131", "0.0081"],
        ["TF-IDF CBF",           "max_features=100.000",        "0.0126", "0.0073"],
        ["Hybrid Klasik",        "alpha=0.5",                   "0.0146", "0.0092"],
        ["Item-kNN",             "shrinkage=2000",              "0.0195", "0.0132"],
        ["Pop Recency",          "window_days=180",             "0.0217", "0.0129"],
        ["Hybrid Baru",          "w_kNN=0.6, w_CBF=0.2, w_Pop=0.2", "0.0279", "0.0165"],
    ], widths=[3.5*cm, 6*cm, 2.5*cm, 2.5*cm]),
    sp(4),
    b("Hybrid Baru dengan config terpilih mencapai <b>NDCG@10=0.0165</b> dan <b>Recall@10=0.0279</b> "
      "pada warm-validation — meningkat signifikan dibanding semua model sebelumnya. "
      "Konfigurasi ini akan di-freeze dan dievaluasi pada test set di W13."),
    sp(),
]

# 9. Reproducibility
story += sec("9. Reproducibility Settings")
story += [
    bl("<b>Random seed:</b> 42 — dikodekan di src/config.py (RANDOM_SEED)."),
    bl("<b>Config terpusat:</b> src/config.py — semua hyperparameter dan search space."),
    bl("<b>Run ID format:</b> model_param_val_seed42 (contoh: mf_components32_seed42)."),
    bl("<b>Experiment log:</b> results/experiment_log.csv — timestamp, git commit, params, metrik per run."),
    bl("<b>Metrik seleksi:</b> NDCG@10 tertinggi; Recall@10 sebagai tie-breaker (konsisten di semua model)."),
    sp(),
]

# 10. Kontribusi
story += sec("10. Kontribusi Anggota")

kontribusi_style = TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), BLUE),
    ("TEXTCOLOR",  (0, 0), (-1, 0), WHITE),
    ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
    ("FONTSIZE",   (0, 0), (-1, -1), 8),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, GRAY]),
    ("GRID",       (0, 0), (-1, -1), 0.4, colors.grey),
    ("VALIGN",     (0, 0), (-1, -1), "TOP"),
    ("TOPPADDING",    (0, 0), (-1, -1), 6),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ("LEFTPADDING",   (0, 0), (-1, -1), 6),
])

story += [
    Table([
        [mkp("<b>Anggota</b>"), mkp("<b>Kontribusi CP3</b>")],
        [mkp("Eunike Purba"),
         mkp("Implementasi konfigurasi terpusat (src/config.py) — mendefinisikan semua "
             "hyperparameter search space, default values, dan random seed untuk reproducibility.")],
        [mkp("Anastasya Siahaan"),
         mkp("Update tiga baseline agar membaca parameter dari config.py; "
             "membuat experiment matrix dan Progress Report; "
             "verifikasi semua baseline berjalan dengan config baru.")],
        [mkp("Yolanda Saragih"),
         mkp("Implementasi utilitas logging eksperimen (src/experiment_log.py) — mencatat setiap run "
             "beserta run ID, timestamp, git commit hash, parameter, dan metrik ke CSV.")],
        [mkp("Theresia Silaban"),
         mkp("Implementasi skrip tuning otomatis (src/tune_hyperparameters.py) — mengevaluasi semua "
             "kombinasi search space untuk 6 model pada warm-validation dan melaporkan konfigurasi terbaik "
             "berdasarkan NDCG@10.")],
    ], colWidths=[3.5*cm, 13*cm], repeatRows=1, style=kontribusi_style),
    sp(),
]

# 11. Evidence GitHub
story += sec("11. Evidence GitHub")
story += [
    bl("Commit: <i>CP3: add centralized experiment config and hyperparameter search space</i>"),
    bl("Commit: <i>CP3: add experiment matrix and run logging utility</i>"),
    bl("Commit: <i>CP3: add hyperparameter tuning script via validation set</i>"),
    bl("Commit: <i>CP3: update baselines to use config.py, add progress report</i>"),
    bl("Commit: <i>menjalankan tes</i> — 40 kombinasi tuning, experiment_log.csv diperbarui"),
    sp(4),
    b("Repo: https://github.com/AnastasyaSiahaaan/Kelompok08-SisRek-26-27"),
]

# Footer
story += [
    sp(8),
    HRFlowable(width="100%", thickness=0.5, color=colors.grey, spaceAfter=4),
    Paragraph("Kelompok 08 — 12S4054 Sistem Rekomendasi — Institut Teknologi Del — Semester Gasal 2026/2027",
              subtitle_style),
]

# ---------------------------------------------------------------------------
# Build PDF
# ---------------------------------------------------------------------------
doc = SimpleDocTemplate(
    str(OUTPUT_PATH),
    pagesize=A4,
    rightMargin=2*cm, leftMargin=2*cm,
    topMargin=2*cm, bottomMargin=2*cm,
)
doc.build(story)
print(f"PDF berhasil dibuat: {OUTPUT_PATH}")
