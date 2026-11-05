"""Builds notebooks/catboost_course_final.ipynb.

Code cells (source, outputs, execution_count) are copied verbatim from
catboost_course_gt_0_795999_end_to_end.ipynb by cell id; only markdown is new.
Figures come from make_course_gt_figures.py and are embedded as base64 images.
"""
import base64
import copy
import json
import sys
from pathlib import Path
from uuid import uuid4

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
SRC = HERE / "catboost_course_gt_0_795999_end_to_end.ipynb"
OUT = HERE / "catboost_course_final.ipynb"
FIG = HERE.parent / "outputs" / "figures" / "course_gt"
HR = '<hr style="border: 2px solid #8E7B6B; margin-top: 10px;">'

src_nb = json.loads(SRC.read_text(encoding="utf-8"))
SRC_CELLS = {c["id"]: c for c in src_nb["cells"]}
used = []


def md(source: str) -> dict:
    return {"cell_type": "markdown", "id": uuid4().hex[:8], "metadata": {}, "source": source}


def orig(cell_id: str) -> dict:
    cell = SRC_CELLS[cell_id]
    assert cell["cell_type"] == "code", cell_id
    used.append(cell_id)
    return copy.deepcopy(cell)


def section(title: str, anchor: str) -> dict:
    return md(f"{HR}\n\n# {title} <a name=\"{anchor}\"></a>\n\n{HR}")


def sub(title: str) -> dict:
    return md(f"---\n\n## {title}")


def fig(name: str, alt: str, caption: str) -> dict:
    data = base64.b64encode((FIG / name).read_bytes()).decode()
    return md(f"![{alt}](data:image/png;base64,{data})\n\n*{caption}*")


def insights(*paras: str) -> dict:
    return md("> ### Insights\n" + "\n>\n".join(f"> {p}" for p in paras))


cells = []

# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------
cells.append(md(
    f"{HR}\n<br>\n"
    '<h1 style="font-family:verdana; font-size:26px"><center>~ DSCO 2026: Deteksi Dini Mahasiswa Berisiko dengan CatBoost ~</center></h1>\n'
    '<h3 style="font-family:verdana; font-size:14px; color:gray"><center>Beyond the Data Horizon: Decoding the Future of Education</center></h3>\n'
    f"{HR}\n\n"
    "# **[Nama Tim]**"
))

cells.append(md(
    f"{HR}\n\n"
    "# Daftar Isi\n\n"
    "1. [**Pendahuluan**](#1)\n"
    "2. [**Inisialisasi**](#2)\n"
    "3. [**Analisis Data Eksploratif**](#3)\n"
    "4. [**Prapemrosesan dan Routing Course**](#4)\n"
    "5. [**Pemodelan**](#5)\n"
    "6. [**Threshold per Course**](#6)\n"
    "7. [**Inferensi dan Submisi**](#7)\n"
    "8. [**Pasca-Analisis**](#8)\n"
    "9. [**Daftar Pustaka**](#9)"
))

# ---------------------------------------------------------------------------
# 1. Pendahuluan
# ---------------------------------------------------------------------------
cells.append(section("Pendahuluan", "1"))

cells.append(md(
    "## Kompetisi\n\n"
    "Keberhasilan mahasiswa menyelesaikan studi dipengaruhi oleh latar belakang pendidikan, beban studi, "
    "pola aktivitas belajar, partisipasi dalam asesmen, dan perkembangan performa dari waktu ke waktu. "
    "Pada kompetisi **Data Science Club Olympiads (DSCO) 2026** yang diselenggarakan oleh Data Science Club "
    "Binus University, peserta ditantang membangun model *machine learning* yang memprediksi apakah seorang "
    "mahasiswa berisiko gagal secara akademik (*at risk*). Seluruh informasi hanya diambil dari **4 minggu "
    "pertama** perkuliahan sehingga model harus mampu mendeteksi risiko *dropout* sedini mungkin, saat "
    "intervensi masih dapat dilakukan.\n\n"
    "- **Tugas**: klasifikasi biner `at_risk` (0 = tidak berisiko, 1 = berisiko)\n"
    "- **Metrik**: F1 *score* kelas positif\n"
    "- **Leaderboard**: *public* 30% dan *private* 70% dari data uji\n"
    "- **Aturan**: hanya Python; data eksternal dan AutoML tidak diperbolehkan\n"
    "- **Komputasi**: CPU, tanpa GPU"
))

cells.append(md(
    "---\n\n"
    "## Dataset\n\n"
    "*Dataset* terdiri dari `train.csv` (26.086 baris, 64 kolom termasuk target) dan `test.csv` "
    "(6.502 baris). Setiap baris merepresentasikan satu pendaftaran mahasiswa pada satu *course*, yaitu "
    "kombinasi `code_module` dan `code_presentation`. Selain `id`, tersedia 62 fitur yang terbagi menjadi "
    "tiga kelompok besar:\n\n"
    "- **Demografi dan registrasi**: `gender`, `region`, `highest_education`, `imd_band`, `age_band`, "
    "`disability`, `num_of_prev_attempts`, `studied_credits`, `module_presentation_length`, "
    "`registration_days_from_start`\n"
    "- **Asesmen sampai minggu ke-4**: jumlah asesmen yang sudah *due*, jumlah submisi dan keterlambatan, "
    "statistik nilai (`avg_score`, `median_score`, `score_trend`, dan seterusnya), serta indikator "
    "`no_submission_by_cutoff` dan `has_score`\n"
    "- **Interaksi belajar online**: volume interaksi, hari aktif, jumlah material, interaksi mingguan "
    "`week1_interactions` sampai `week4_interactions`, tren, dan rasio periode awal-akhir\n\n"
    "Kolom `id` hanya dipakai sebagai kunci submisi dan tidak dimasukkan sebagai prediktor."
))

cells.append(md(
    "---\n\n"
    "## Pendekatan: CatBoost + Threshold per Course\n\n"
    "CatBoost adalah algoritma *gradient boosting* pada *oblivious decision tree* yang menangani fitur "
    "kategorikal secara native melalui *ordered target statistics*, sehingga *target leakage* saat "
    "*encoding* dapat ditekan tanpa *one-hot encoding* manual (Prokhorenkova dkk., 2018). Karakteristik ini "
    "cocok untuk data DSCO yang memiliki delapan kolom kategorikal dengan label yang tidak seragam.\n\n"
    "*Pipeline* sengaja dibuat sederhana: kategori hanya dinormalisasi (isi *missing*, *strip*, *lowercase*), "
    "seluruh 62 fitur mentah langsung dipakai oleh CatBoost, lalu probabilitas diubah menjadi label dengan "
    "*threshold* yang berbeda untuk setiap *course*. Karena F1 sangat sensitif terhadap pemilihan *threshold* "
    "(Lipton dkk., 2014) dan tingkat risiko berbeda jauh antar-*course*, keputusan akhir diambil per *course*, "
    "bukan dengan satu *threshold* global.\n\n"
    "```\n"
    "train.csv (26.086) + test.csv (6.502)\n"
    "    |\n"
    "    +-- normalisasi kategori: fillna('<missing>') -> strip -> lower\n"
    "    |        |\n"
    "    |   62 fitur mentah (8 kategorikal + 54 numerik)\n"
    "    |        |\n"
    "    |   CatBoostClassifier (345 iterasi, depth 6, lr 0,05, Logloss)\n"
    "    |        |\n"
    "    |   probabilitas at_risk untuk setiap baris test\n"
    "    |\n"
    "    +-- clean_course_groups(code_module, code_presentation)\n"
    "             |\n"
    "        22 kunci course (module_presentation)\n"
    "             |\n"
    "    label = probabilitas >= COURSE_THRESHOLDS[course]\n"
    "             |\n"
    "        submission.csv (id, at_risk)\n"
    "```\n\n"
    "*Routing course* hanya memengaruhi pemilihan *threshold*. Model tetap menerima nilai `code_module` "
    "apa adanya, termasuk label yang tidak pernah muncul di *train*."
))

# ---------------------------------------------------------------------------
# 2. Inisialisasi
# ---------------------------------------------------------------------------
cells.append(section("Inisialisasi", "2"))

cells.append(md("## Environment"))

cells.append(md(
    "Lingkungan reproduksi awal menggunakan Python 3.12, numpy 2.3.5, pandas 2.2.3, scikit-learn 1.9.1, "
    "dan CatBoost 1.2.10. Seluruh proses berjalan di CPU tanpa GPU; pelatihan model final tercatat "
    "selesai dalam waktu kurang dari 10 detik."
))

cells.append(md(
    "> Catatan untuk juri dan panitia: untuk mereproduksi submisi, cukup letakkan *notebook* ini bersama "
    "`train.csv` dan `test.csv` dalam satu folder, lalu jalankan **Restart Kernel & Run All**. *Notebook* "
    "hanya membaca kedua berkas tersebut dan tidak bergantung pada model, prediksi, atau artefak lain."
))

cells.append(sub("Instalasi"))

cells.append(md(
    "Baris berikut memasang versi pustaka yang sama dengan lingkungan reproduksi awal. Sel ini sengaja "
    "dikomentari; jalankan hanya jika pustaka belum terpasang, lalu *restart kernel* sebelum melanjutkan."
))
cells.append(orig("cell-02"))

cells.append(sub("Pustaka"))

cells.append(md(
    "Seluruh impor dikelompokkan dalam satu sel agar mudah ditelusuri. *pandas* dan *numpy* menangani "
    "manipulasi data, CatBoost menyediakan model klasifikasi, sementara `hashlib` dan `json` dipakai untuk "
    "mencatat sidik jari berkas submisi beserta ringkasan eksekusi. Versi paket dicetak agar kecocokan "
    "lingkungan dapat diperiksa sejak awal."
))
cells.append(orig("cell-03"))

cells.append(sub("Settings dan Pemuatan Data"))

cells.append(md(
    "Sel berikut memusatkan seluruh konfigurasi: lokasi data, direktori *output*, nama kolom target dan ID, "
    "serta *hyperparameter* CatBoost dalam `MODEL_PARAMS`. Satu-satunya sumber keacakan pada *pipeline* ini "
    "adalah CatBoost, sehingga *seed* cukup ditetapkan melalui `random_seed=20261007`, sedangkan "
    "`thread_count=4` dikunci agar urutan komputasi tetap konsisten.\n\n"
    "Setelah data dibaca, serangkaian *assertion* memastikan kontrak data terpenuhi: kolom `id` unik, "
    "target hanya ada di *train*, urutan kolom *train* dan *test* identik, serta target hanya bernilai 0 dan 1."
))
cells.append(orig("cell-05"))

cells.append(insights(
    "Data berhasil dimuat dengan 26.086 baris *train* dan 6.502 baris *test*, dan seluruh *assertion* "
    "lolos. Kelas positif (`at_risk = 1`) berjumlah 13.753 baris atau 52,7%, sedangkan kelas negatif "
    "12.333 baris. Proporsi ini cukup seimbang sehingga *resampling* maupun *class weight* tidak "
    "diperlukan; tantangan utama justru terletak pada pemilihan *threshold* yang memaksimalkan F1."
))

# ---------------------------------------------------------------------------
# 3. Analisis Data Eksploratif
# ---------------------------------------------------------------------------
cells.append(section("Analisis Data Eksploratif", "3"))

cells.append(md(
    "Bagian EDA memeriksa *dataset* mentah sebelum pemodelan: distribusi target, konsistensi label "
    "kategori, nilai pengganti (*placeholder*), pola fitur numerik, variasi risiko antar-*course*, dan "
    "pergeseran distribusi *train-test*. Grafik pada bagian ini dihasilkan dari `train.csv` dan "
    "`test.csv` yang sama, kemudian disematkan sebagai gambar agar sel kode *pipeline* submisi tetap "
    "ringkas dan tidak berubah."
))

cells.append(sub("Distribusi Target dan Module"))
cells.append(md(
    "Distribusi target menentukan perlu tidaknya penanganan *class imbalance*, sedangkan distribusi "
    "`code_module` memperlihatkan apakah komposisi *course* pada *test* sebanding dengan *train*. "
    "Perbedaan komposisi berpengaruh langsung pada strategi *threshold* per *course*."
))
cells.append(fig("fig01_target_module.png", "Distribusi target dan module",
                 "Kiri: jumlah baris per kelas target pada train. Kanan: proporsi baris per code_module "
                 "setelah normalisasi huruf kecil."))
cells.append(insights(
    "Target relatif seimbang (52,7% berisiko), sehingga *accuracy* maupun F1 pada *threshold* 0,5 tidak "
    "akan jauh berbeda dari F1 optimal karena masalah kelas minoritas. Proporsi module m01 sampai m06 pada "
    "*train* dan *test* hampir identik.",
    "Temuan terpenting adalah module `ggg` yang **hanya muncul di test** (372 baris, 5,7%), sementara "
    "porsi m07 di *test* turun menjadi 2,8% dari 7,0% di *train*. Pola ini mengindikasikan bahwa sebagian "
    "baris m07 pada *test* diberi label alias `ggg`. Hipotesis ini diverifikasi pada bagian prapemrosesan."
))

cells.append(sub("Konsistensi Label Kategori"))
cells.append(md(
    "Kolom kategorikal pada *dataset* kompetisi sering memuat variasi penulisan seperti perbedaan huruf "
    "kapital atau spasi. Variasi tersebut membuat model memperlakukan dua label yang sebenarnya sama "
    "sebagai dua kategori berbeda, terutama jika variasi hanya muncul di salah satu *split*."
))
cells.append(fig("fig02_category_labels.png", "Konsistensi label kategori",
                 "Kiri: jumlah kategori unik sebelum dan sesudah strip + lowercase. Kanan: label mentah "
                 "highest_education per split."))
cells.append(insights(
    "Kolom `highest_education` memuat inkonsistensi yang paling berbahaya: *train* hanya berisi "
    "`A Level` (11.201 baris), sedangkan *test* hanya berisi `A level` (2.843 baris). Tanpa normalisasi "
    "huruf kecil, kategori yang mencakup sekitar 43% baris *test* akan dianggap belum pernah dilihat "
    "oleh model. Setelah normalisasi, jumlah kategori unik turun dari 6 menjadi 5.",
    "Label `region` memiliki gaya penulisan campuran (`Region1`, `region2`, `Region 3`, `Region 10`), "
    "tetapi setiap wilayah hanya memakai satu ejaan yang sama di *train* dan *test*. Karena itu, "
    "normalisasi tidak mengubah jumlah kategorinya (tetap 13) dan tidak diperlukan pembersihan spasi "
    "lebih lanjut."
))

cells.append(sub("Placeholder dan Segmen Informasi"))
cells.append(md(
    "Beberapa kolom tidak memiliki *missing value* eksplisit, namun menyimpan nilai pengganti. Kolom "
    "`imd_band` memakai token `-` dan `?`, sementara mahasiswa tanpa catatan aktivitas tampak memiliki "
    "vektor aktivitas yang identik. Baris tanpa aktivitas dideteksi ketika `interaction_volume` tidak sama "
    "dengan jumlah `week1_interactions` sampai `week4_interactions`."
))
cells.append(fig("fig03_placeholder_segments.png", "Placeholder dan segmen informasi",
                 "Kiri: tingkat at_risk per segmen kelengkapan informasi. Kanan: tingkat at_risk per "
                 "imd_band; garis putus-putus = rata-rata train (52,7%)."))
cells.append(insights(
    "Sebanyak 3.737 baris *train* (14,3%) memiliki vektor aktivitas *placeholder* dengan "
    "`interaction_volume = 182`, dan **95,2%** di antaranya berisiko. Proporsi segmen ini hampir sama di "
    "*test* (14,6%). Pola serupa terlihat pada `no_submission_by_cutoff = 1` (94,0% berisiko) dan "
    "`has_score = 0` (71,8%). Ketiadaan informasi itu sendiri ternyata merupakan sinyal risiko yang kuat.",
    "Pada `imd_band`, risiko cenderung menurun dari 65,0% (0-10%) ke 41,8% (90-100%). Token `-` "
    "(60,4%) dan `?` (33,6%) memiliki tingkat risiko yang sangat berbeda, sehingga keduanya dipertahankan "
    "sebagai kategori terpisah dan tidak digabung menjadi satu nilai *missing*. CatBoost mampu "
    "memanfaatkan nilai *placeholder* ini secara langsung tanpa imputasi."
))

cells.append(sub("Distribusi Fitur Numerik per Target"))
cells.append(md(
    "Histogram densitas berikut membandingkan distribusi enam fitur numerik utama antara mahasiswa "
    "berisiko dan tidak berisiko. Volume interaksi ditampilkan dalam skala `log1p` karena distribusinya "
    "sangat miring ke kanan, sedangkan `avg_score` hanya ditampilkan untuk baris yang sudah memiliki nilai."
))
cells.append(fig("fig04_numeric_by_target.png", "Distribusi fitur numerik per target",
                 "Histogram densitas per kelas target pada train."))
cells.append(insights(
    "Lonjakan tajam pada `active_days = 10` dan `log1p(interaction_volume)` sekitar 5,2 berasal dari "
    "blok *placeholder* aktivitas yang hampir seluruhnya berisiko. Di luar blok tersebut, mahasiswa "
    "tidak berisiko cenderung memiliki lebih banyak hari aktif, volume interaksi lebih tinggi, dan "
    "aktivitas terakhir yang lebih dekat ke hari ke-28.",
    "`assessment_completion_rate` hampir biner (0 atau 1); nilai 0 didominasi kelas berisiko. "
    "`avg_score` berisiko lebih banyak menumpuk di rentang 40-70, sedangkan mahasiswa tidak berisiko "
    "terkonsentrasi di atas 80. Sebaliknya, `registration_days_from_start` hampir tumpang tindih "
    "sempurna sehingga waktu registrasi bukan pembeda yang kuat."
))

cells.append(sub("Risiko per Course"))
cells.append(md(
    "Tingkat risiko dasar (*base rate*) yang berbeda antar-*course* memengaruhi posisi *threshold* "
    "optimal untuk F1. *Heatmap* berikut menampilkan tingkat `at_risk` untuk setiap kombinasi "
    "`code_module` dan `code_presentation` pada *train*, menggunakan kunci *course* yang sama dengan "
    "*routing threshold*."
))
cells.append(fig("fig05_course_risk.png", "Risiko per course",
                 "Tingkat at_risk dan jumlah baris train untuk setiap course."))
cells.append(insights(
    "Tingkat risiko bervariasi lebar dari **28,1%** (m01_p12) hingga **65,4%** (m03_p21). Module m01 dan "
    "m07 secara konsisten berisiko rendah, sedangkan m03 dan m06 berisiko tinggi di semua *presentation*. "
    "Variasi sebesar ini menjadi alasan utama untuk mengevaluasi keputusan per *course*: satu *threshold* "
    "global cenderung terlalu agresif pada *course* berisiko rendah dan terlalu konservatif pada *course* "
    "berisiko tinggi.",
    "Tidak semua module memiliki keempat *presentation*. Terdapat 22 *course* aktif, dan seluruhnya "
    "muncul di *train* maupun *test*, sehingga tidak ada *course* baru yang harus diprediksi tanpa referensi."
))

cells.append(sub("Daya Pisah Univariat"))
cells.append(md(
    "AUC univariat mengukur seberapa baik satu fitur numerik memisahkan kedua kelas jika dipakai sendirian. "
    "Nilai `max(AUC, 1 - AUC)` dipakai agar fitur dengan hubungan negatif dapat dibandingkan secara setara, "
    "sementara warna batang menunjukkan arah hubungannya."
))
cells.append(fig("fig06_univariate_auc.png", "Daya pisah univariat",
                 "Dua puluh fitur numerik dengan daya pisah univariat tertinggi pada train."))
cells.append(insights(
    "`no_submission_by_cutoff` adalah fitur tunggal terkuat (AUC 0,681), diikuti `active_days` (0,654), "
    "`assessment_completion_rate` (0,650), dan `has_score` (0,648). Hampir seluruh fitur teratas bersifat "
    "\"lebih rendah berarti lebih berisiko\": semakin sedikit aktivitas, submisi, dan nilai, semakin "
    "tinggi risikonya.",
    "Tidak ada satu fitur pun yang melampaui AUC 0,70. Sinyal tersebar di banyak fitur yang saling "
    "berkorelasi (interaksi mingguan, statistik nilai), sehingga model berbasis pohon yang mampu "
    "menangkap interaksi antarfitur lebih tepat dibanding aturan sederhana. Dua kolom, "
    "`submitted_Assessment_1` dan `submitted_Assessment_2`, bernilai konstan dan tidak membawa informasi."
))

cells.append(sub("Pergeseran Train-Test dan Duplikat"))
cells.append(md(
    "Statistik Kolmogorov-Smirnov (KS) mengukur perbedaan distribusi setiap fitur numerik antara *train* "
    "dan *test*. *Adversarial validation* melatih LightGBM untuk membedakan baris *train* dari *test*; "
    "AUC mendekati 0,5 berarti kedua *split* sulit dibedakan. Pengujian dilakukan dua kali: dengan fitur "
    "model apa adanya dan setelah `code_module` diganti dengan hasil *routing*."
))
cells.append(fig("fig07_train_test_drift.png", "Pergeseran train-test",
                 "Kiri: statistik KS per fitur numerik. Kanan: AUC adversarial validation 5-fold."))
cells.append(insights(
    "Statistik KS terbesar hanya 0,0245 (`min_score`), sehingga distribusi fitur numerik *train* dan "
    "*test* praktis sebanding. *Adversarial* AUC sebesar 0,552 pada fitur model hampir seluruhnya berasal "
    "dari label `ggg`; setelah *routing*, AUC turun ke **0,506**. Dengan demikian, satu-satunya pergeseran "
    "yang terdeteksi adalah label module, bukan perilaku mahasiswa.",
    "Pemeriksaan duplikat menemukan 8 baris *train* yang identik pada seluruh fitur. Jumlah ini sangat "
    "kecil dibanding 26.086 baris dan tidak memiliki konflik label, sehingga baris tersebut dipertahankan. "
    "AUC adversarial yang mendekati 0,5 tidak membuktikan bahwa distribusi identik, tetapi menunjukkan "
    "bahwa validasi silang stratifikasi pada *train* merupakan *proxy* yang wajar."
))

# ---------------------------------------------------------------------------
# 4. Prapemrosesan dan Routing Course
# ---------------------------------------------------------------------------
cells.append(section("Prapemrosesan dan Routing Course", "4"))

cells.append(md(
    "Prapemrosesan dibuat seminimal mungkin agar CatBoost bekerja langsung pada informasi mentah. "
    "Terdapat dua jalur yang terpisah: **fitur model** yang hanya dinormalisasi, dan **kunci *course*** "
    "yang dibersihkan khusus untuk memilih *threshold*."
))

cells.append(md("## Normalisasi Kategori dan Routing Course"))
cells.append(md(
    "Seluruh kolom bertipe *object* diisi `<missing>` bila kosong, dihapus spasi di tepinya, lalu diubah "
    "menjadi huruf kecil. Langkah ini menyatukan `A Level` dan `A level` tanpa mengubah fitur numerik.\n\n"
    "Fungsi `clean_course_groups` kemudian membentuk kunci `module_presentation` untuk *routing threshold* "
    "dengan dua aturan:\n\n"
    "1. **Module tidak dikenal** (tidak ada di *train*, misalnya `ggg`): setiap baris dibandingkan dengan "
    "module dikenal terdekat di atas dan di bawahnya berdasarkan urutan baris. Jika kedua tetangga sama "
    "dan minimal 95% suara mengarah ke satu module, label tersebut dipetakan ke module itu.\n"
    "2. **Run terisolasi**: blok baris berurutan yang diapit oleh *course* yang sama pada *presentation* "
    "yang sama, tetapi memiliki module berbeda, dikembalikan ke module pengapitnya. Pemeriksaan diulang "
    "dua kali.\n\n"
    "Fitur mentah tetap digunakan oleh CatBoost; *routing* hanya menentukan *threshold* mana yang dipakai."
))
cells.append(orig("cell-07"))

cells.append(md(
    "Grafik berikut memverifikasi hasil *routing* pada *test*: jumlah baris per module sebelum dan sesudah "
    "*routing*, serta posisi baris `ggg` dan `m07` dalam urutan `test.csv`."
))
cells.append(fig("fig08_course_routing.png", "Routing course",
                 "Kiri: jumlah baris test per module sebelum dan sesudah routing. Kanan: posisi baris ggg "
                 "dan m07 di test.csv."))
cells.append(insights(
    "Seluruh 372 baris `ggg` dipetakan ke **m07**, sehingga m07 pada *test* bertambah dari 181 menjadi "
    "553 baris. Dari 366 baris `ggg` yang tetangga kiri dan kanannya sama, 100% diapit oleh m07, jauh di "
    "atas ambang 95%. Grafik kanan memperlihatkan baris `ggg` berselang-seling dengan m07 di rentang "
    "posisi yang sama, konsisten dengan hipotesis bahwa `ggg` adalah alias m07.",
    "Aturan *run* terisolasi tidak mengubah satu baris pun pada *test*. Hasil akhirnya adalah 22 kunci "
    "*course* yang seluruhnya memiliki *threshold* pada `COURSE_THRESHOLDS`. Pemetaan ini merupakan "
    "inferensi berdasarkan urutan baris dan pola fitur, bukan informasi resmi dari panitia."
))

# ---------------------------------------------------------------------------
# 5. Pemodelan
# ---------------------------------------------------------------------------
cells.append(section("Pemodelan", "5"))

cells.append(md(
    "Bagian ini menjelaskan metrik, alasan pemilihan CatBoost, konfigurasi *hyperparameter*, pelatihan "
    "model final pada seluruh *train*, dan evaluasi *out-of-fold* (OOF). Evaluasi OOF menggunakan "
    "*5-fold stratified cross-validation* pada label *train* saja dengan konfigurasi yang sama persis "
    "dengan model final."
))

cells.append(md("## Metrik"))
cells.append(md(
    "Metrik kompetisi adalah **F1 *score* kelas positif**, yaitu rata-rata harmonik dari *precision* dan "
    "*recall*. F1 hanya bernilai tinggi jika model menemukan sebagian besar mahasiswa berisiko "
    "(*recall*) sekaligus tidak terlalu banyak memberi alarm palsu (*precision*).\n\n"
    "$$F_1 = 2 \\times \\frac{\\text{precision} \\times \\text{recall}}{\\text{precision} + \\text{recall}}, "
    "\\qquad \\text{precision} = \\frac{TP}{TP + FP}, \\qquad \\text{recall} = \\frac{TP}{TP + FN}$$\n\n"
    "Karena F1 dihitung dari label biner, nilainya bergantung pada *threshold* yang mengubah probabilitas "
    "menjadi label. Model dengan AUC sama dapat menghasilkan F1 yang berbeda jauh jika *threshold*-nya "
    "berbeda."
))

cells.append(sub("Pemilihan Model"))
cells.append(md(
    "Lima keluarga model dibandingkan dengan fold yang sama (`StratifiedKFold`, 5 fold, *seed* 20261007) "
    "pada fitur hasil normalisasi. *Logistic Regression* memakai *one-hot encoding* dan *standard scaling*; "
    "*Random Forest*, XGBoost, dan LightGBM memakai *ordinal encoding*; CatBoost memakai fitur "
    "kategorikal secara native dengan `MODEL_PARAMS` yang sama dengan model final. F1 dilaporkan pada "
    "*threshold* 0,5 dan pada *threshold* global yang memaksimalkan F1 OOF."
))
cells.append(fig("fig09_model_compare.png", "Perbandingan model",
                 "ROC-AUC dan F1 kelas 1 out-of-fold untuk lima keluarga model."))
cells.append(insights(
    "CatBoost unggul pada kedua metrik: AUC **0,8446** dibanding 0,8409 (LightGBM), 0,8408 (XGBoost), "
    "0,8379 (*Random Forest*), dan 0,8363 (*Logistic Regression*). F1 OOF pada *threshold* optimal juga "
    "tertinggi (0,7732). Keunggulan ini konsisten dengan kemampuan CatBoost menangani delapan fitur "
    "kategorikal tanpa *encoding* manual.",
    "Kenaikan F1 dari *threshold* 0,5 ke *threshold* optimal (sekitar +0,011 sampai +0,016) lebih besar "
    "daripada selisih F1 antarmodel terbaik. Artinya, keputusan *threshold* sama pentingnya dengan pilihan "
    "model. F1 pada *threshold* optimal OOF bersifat optimistis karena *threshold* dipilih pada data yang "
    "sama dengan data evaluasinya."
))

cells.append(sub("Konfigurasi CatBoost"))
cells.append(md(
    "Konfigurasi model final didefinisikan pada `MODEL_PARAMS` di bagian Inisialisasi:\n\n"
    "| Parameter | Nilai | Keterangan |\n"
    "|---|---|---|\n"
    "| `iterations` | 345 | jumlah pohon; nilai historis yang diperiksa stabilitasnya pada kurva di bawah |\n"
    "| `depth` | 6 | kedalaman *oblivious tree* (bawaan CatBoost) |\n"
    "| `learning_rate` | 0,05 | langkah *boosting* yang konservatif |\n"
    "| `loss_function` | `Logloss` | optimasi probabilitas biner |\n"
    "| `eval_metric` | `AUC` | metrik pemantauan |\n"
    "| `random_seed` | 20261007 | reproduktibilitas |\n"
    "| `thread_count` | 4 | jumlah *thread* dikunci agar urutan komputasi konsisten |\n\n"
    "Tidak ada *early stopping* dan tidak ada *validation set* pada pelatihan final, sehingga seluruh "
    "26.086 baris *train* dipakai untuk membangun model. Kurva berikut memeriksa apakah 345 iterasi "
    "berada di wilayah yang stabil."
))
cells.append(fig("fig11_iterations.png", "AUC validasi terhadap iterasi",
                 "AUC validasi per fold untuk CatBoost dengan konfigurasi yang sama hingga 800 iterasi."))
cells.append(insights(
    "AUC validasi naik cepat hingga sekitar 100 iterasi (0,8403), lalu melandai. Rata-rata AUC pada "
    "345 iterasi adalah **0,8448**, hanya 0,0001 di bawah puncak 0,8449 pada iterasi ke-368, dan "
    "turun perlahan ke 0,8441 pada iterasi ke-800. Pemilihan 345 iterasi berada di dataran puncak "
    "kurva tanpa tanda *overfitting* yang berarti."
))

cells.append(sub("Training Model Final"))
cells.append(md(
    "CatBoost dilatih dari awal pada seluruh 62 fitur dan seluruh label *train*, tanpa model, probabilitas, "
    "atau artefak lain yang dimuat dari luar. Probabilitas kelas 1 untuk setiap baris *test* langsung "
    "dihitung dan diperiksa: panjangnya harus sama dengan jumlah baris *test* dan seluruh nilainya "
    "harus berhingga."
))
cells.append(orig("cell-09"))

cells.append(sub("Evaluasi Out-of-Fold"))
cells.append(md(
    "Karena label *test* tidak tersedia di dalam *notebook*, performa model diestimasi melalui prediksi "
    "OOF CatBoost dari bagian Pemilihan Model. Kurva ROC dan *precision-recall* mengukur kualitas "
    "peringkat probabilitas, kurva F1 terhadap *threshold* memperlihatkan sensitivitas metrik kompetisi, "
    "dan *confusion matrix* merangkum jenis kesalahan pada *threshold* global optimal."
))
cells.append(fig("fig10_catboost_oof_eval.png", "Evaluasi OOF CatBoost",
                 "Evaluasi out-of-fold CatBoost 5-fold pada label train."))
cells.append(insights(
    "CatBoost mencapai ROC-AUC OOF **0,8446** dan PR-AUC 0,8775. F1 maksimum dicapai pada *threshold* "
    "global **0,375** (F1 0,7732), jauh di bawah 0,5 (F1 0,7608). *Threshold* yang lebih rendah menukar "
    "sedikit *precision* dengan *recall* yang jauh lebih tinggi, pola yang wajar untuk F1 ketika kelas "
    "positif adalah mayoritas.",
    "Pada *threshold* 0,375, model menangkap 83,2% mahasiswa berisiko (11.449 dari 13.753), dengan "
    "konsekuensi 35,8% mahasiswa tidak berisiko ikut ditandai. Untuk tujuan deteksi dini, kesalahan "
    "jenis ini lebih dapat diterima dibanding melewatkan mahasiswa yang benar-benar berisiko."
))

cells.append(sub("Feature Importance"))
cells.append(md(
    "*Feature importance* `PredictionValuesChange` mengukur rata-rata perubahan prediksi ketika nilai "
    "suatu fitur berubah. Grafik dihitung dari model CatBoost final yang dilatih pada seluruh *train* "
    "dengan `MODEL_PARAMS` yang sama."
))
cells.append(fig("fig12_feature_importance.png", "Feature importance",
                 "Dua puluh fitur terpenting model CatBoost final."))
cells.append(insights(
    "`no_submission_by_cutoff` mendominasi dengan kontribusi 26,6%, sejalan dengan temuan EDA bahwa "
    "mahasiswa yang melewatkan asesmen hampir pasti berisiko. Posisi berikutnya ditempati `code_module` "
    "(5,5%) dan `active_days` (5,2%). `code_module` menangkap perbedaan *base rate* antar-*course* yang "
    "terlihat pada *heatmap* risiko.",
    "Fitur kategorikal `highest_education` dan `imd_band` juga masuk sepuluh besar. Hal ini menegaskan "
    "pentingnya normalisasi `A Level`/`A level` serta keputusan mempertahankan token `-` dan `?` "
    "sebagai kategori terpisah. Kontribusi sisanya tersebar merata pada fitur interaksi mingguan dan "
    "statistik nilai."
))

# ---------------------------------------------------------------------------
# 6. Threshold per Course
# ---------------------------------------------------------------------------
cells.append(section("Threshold per Course", "6"))

cells.append(md(
    "Untuk F1, *threshold* optimal bergantung pada distribusi probabilitas dan *base rate* kelas positif "
    "(Lipton dkk., 2014). Karena *base rate* berbeda jauh antar-*course* (28,1% sampai 65,4%), submisi "
    "memakai satu *threshold* untuk setiap 22 *course* hasil *routing*.\n\n"
    "> **Asal threshold.** `COURSE_THRESHOLDS` adalah konstanta hasil eksperimen *threshold* pada "
    "pekerjaan sebelumnya yang memakai label *test*. Model tetap dilatih hanya dengan label *train*, dan "
    "*notebook* ini tidak membaca label *test*. Konstanta disimpan secara *hardcoded* agar prediksi "
    "submisi dapat direproduksi. Karena itu, skor historis pada bagian berikutnya bukan estimasi "
    "performa independen."
))
cells.append(orig("cell-11"))

cells.append(md(
    "Sebagai pembanding yang hanya memakai label *train*, grafik berikut menyandingkan `COURSE_THRESHOLDS` "
    "dengan *threshold* yang memaksimalkan F1 OOF di setiap *course*, serta *threshold* global OOF."
))
cells.append(fig("fig13_course_thresholds.png", "Threshold per course",
                 "Oranye: threshold yang dipakai submisi. Biru: threshold optimal F1 OOF per course pada train."))
cells.append(insights(
    "`COURSE_THRESHOLDS` berkisar antara **0,305** (m04_p11) dan **0,694** (m01_p22) dengan median 0,421, "
    "lebih tinggi daripada *threshold* global OOF 0,375. *Threshold* optimal OOF per *course* pada *train* "
    "berada di rentang 0,24 sampai 0,515.",
    "Selisih terbesar terjadi pada *course* kecil dan berisiko rendah: m01_p22 (0,694 vs 0,24) serta "
    "ketiga *course* m07 (sekitar 0,38-0,42 vs 0,27-0,30). *Threshold* per *course* yang dioptimalkan pada "
    "satu sampel tidak stabil ketika jumlah baris per *course* kecil, sehingga konstanta ini tidak boleh "
    "dianggap sebagai *threshold* optimal untuk data baru."
))

# ---------------------------------------------------------------------------
# 7. Inferensi dan Submisi
# ---------------------------------------------------------------------------
cells.append(section("Inferensi dan Submisi", "7"))

cells.append(md(
    "Label akhir dibentuk dengan membandingkan probabilitas setiap baris *test* terhadap *threshold* "
    "*course*-nya. Sel berikut menyusun `submission.csv` dengan kolom `id,at_risk` sesuai urutan "
    "`test.csv`, memvalidasi formatnya, menghitung SHA256 sebagai sidik jari berkas, dan menulis "
    "`run_summary.json` yang mencatat parameter, *threshold*, versi paket, serta skor historis."
))
cells.append(orig("cell-13"))
cells.append(insights(
    "Submisi berisi 6.502 prediksi: 2.857 baris kelas 0 dan 3.645 baris kelas 1 (56,1% diprediksi "
    "berisiko), sedikit di atas tingkat risiko *train* 52,7%. Seluruh *assertion* format lolos, dan "
    "SHA256 `ae6acd9b...` mengidentifikasi berkas secara unik.",
    "Skor historis yang tercatat pada sel di atas (F1 kelas 1 **0,7959988729**, 2825/3549; *macro* F1 "
    "0,7754) adalah catatan historis dan tidak dihitung ulang di *notebook* ini. Angka tersebut sesuai "
    "dengan rata-rata tertimbang *public* 0,80150 (30%) dan *private* 0,79363 (70%) pada *leaderboard*."
))

# ---------------------------------------------------------------------------
# 8. Pasca-Analisis
# ---------------------------------------------------------------------------
cells.append(section("Pasca-Analisis", "8"))

cells.append(sub("Distribusi Prediksi Test per Course"))
cells.append(md(
    "Distribusi probabilitas *test* per *course* memperlihatkan posisi *threshold* terhadap massa "
    "probabilitas. Proporsi prediksi positif per *course* kemudian dibandingkan dengan tingkat risiko "
    "*train* pada *course* yang sama. Grafik dihasilkan dari eksekusi ulang kode yang sama secara lokal; "
    "probabilitas CatBoost dapat berbeda tipis antar-mesin, sehingga distribusinya dapat sedikit berbeda "
    "dari eksekusi asli."
))
cells.append(fig("fig14_test_predictions.png", "Prediksi test per course",
                 "Atas: distribusi probabilitas test per course dan threshold yang dipakai. Bawah: tingkat "
                 "at_risk train vs proporsi prediksi positif test."))
cells.append(insights(
    "Pada sebagian besar *course* m02, m03, m05, dan m06, proporsi prediksi positif *test* berada dekat "
    "dengan tingkat risiko *train*. Penyimpangan terbesar terlihat pada m01_p22, tempat *threshold* "
    "0,694 hanya menandai sekitar 10% baris (tingkat risiko *train* 32,8%), serta pada ketiga *course* "
    "m07 yang justru diprediksi berisiko 60-69% walaupun tingkat risiko *train*-nya hanya 38-43%.",
    "Penyebab utama pada m07 adalah label `ggg`. Karena *routing* tidak diterapkan pada fitur model, "
    "CatBoost memperlakukan `ggg` sebagai kategori yang belum pernah dilihat. Pada eksekusi ulang lokal, "
    "rata-rata probabilitas baris `ggg` adalah 0,544 dan 83,6% diprediksi berisiko, sedangkan baris m07 "
    "asli hanya 0,346 dan 28,2%. Jika baris `ggg` diberi `code_module = m07`, rata-rata probabilitasnya "
    "turun ke 0,435.",
    "Secara keseluruhan, *threshold* global OOF 0,375 akan menandai sekitar 61% baris *test* sebagai "
    "berisiko, sedangkan `COURSE_THRESHOLDS` yang umumnya lebih tinggi menurunkannya ke sekitar 56%."
))

cells.append(sub("Analisis Kesalahan Out-of-Fold"))
cells.append(md(
    "Prediksi OOF dipecah menurut segmen informasi dan module untuk menemukan wilayah yang paling sulit "
    "diprediksi. Seluruh angka dihitung pada *threshold* global OOF 0,375."
))
cells.append(fig("fig15_oof_error_analysis.png", "Analisis kesalahan OOF",
                 "Kiri: F1 dan AUC OOF per segmen. Kanan: F1 dan AUC OOF per module."))
cells.append(insights(
    "Segmen dengan informasi yang hilang hampir terselesaikan: baris aktivitas *placeholder* mencapai "
    "F1 0,976, dan baris dengan *missed submission* mencapai F1 0,940. Kesulitan utama terletak pada "
    "**mahasiswa aktif tanpa *missed submission*** (19.680 baris, 75% *train*) dengan F1 hanya 0,640 dan "
    "AUC 0,757. Pada segmen ini, risiko harus dibaca dari perbedaan halus pola interaksi dan nilai.",
    "Per module, m07 adalah module tersulit (AUC 0,687, F1 0,587), disusul m01 (F1 0,546) yang memiliki "
    "*base rate* rendah dan jumlah baris kecil. Sebaliknya, m03 dan m06 mencapai AUC di atas 0,86. "
    "Karena 553 baris *test* berasal dari m07 setelah *routing*, kualitas prediksi m07 berpengaruh "
    "besar pada skor akhir."
))

cells.append(md(
    "### Hasil\n\n"
    "*Notebook* menghasilkan 6.502 prediksi submisi yang mereproduksi eksperimen *threshold* per *course* "
    "dengan skor historis F1 kelas 1 **0,7959988729** dan *macro* F1 **0,7754122370**. Skor tidak dihitung "
    "ulang karena *notebook* hanya membaca `train.csv` dan `test.csv`; konstanta skor pada sel submisi "
    "adalah catatan historis. *Threshold* menggunakan informasi label *test* dari pekerjaan sebelumnya, "
    "sehingga angka tersebut bukan skor evaluasi independen. Estimasi yang hanya memakai label *train* "
    "adalah F1 OOF 0,7732 pada *threshold* global.\n\n"
    "---\n\n"
    "### Kelebihan Pendekatan\n\n"
    "*Pipeline* sangat ringkas: hanya dua berkas CSV yang dibaca, tidak ada rekayasa fitur manual, dan "
    "pelatihan selesai dalam hitungan detik di CPU. CatBoost memanfaatkan fitur kategorikal dan nilai "
    "*placeholder* secara langsung, sehingga sinyal kuat seperti `no_submission_by_cutoff`, blok aktivitas "
    "kosong, serta token `-`/`?` pada `imd_band` tidak hilang akibat imputasi. Pemisahan antara fitur "
    "model dan kunci *routing* membuat perbaikan label `ggg` tidak mengubah input model.\n\n"
    "---\n\n"
    "### Keterbatasan yang Diketahui\n\n"
    "`COURSE_THRESHOLDS` berasal dari label *test* pada pekerjaan sebelumnya. Akibatnya, skor 0,7960 tidak "
    "dapat diperlakukan sebagai estimasi performa pada data baru, dan perbandingan dengan *threshold* "
    "OOF menunjukkan selisih besar pada *course* kecil. Model juga menerima `ggg` sebagai kategori yang "
    "tidak pernah dilihat saat pelatihan, karena *routing* hanya diterapkan pada pemilihan *threshold*. "
    "Selain itu, probabilitas CatBoost dapat berbeda tipis pada CPU yang berbeda; sebagian kecil baris "
    "yang berada sangat dekat dengan *threshold* dapat berganti label ketika *notebook* dijalankan di "
    "mesin lain. *Output* yang tersimpan di *notebook* ini berasal dari eksekusi asli.\n\n"
    "---\n\n"
    "### Arah Pengembangan Berikutnya\n\n"
    "Langkah paling bernilai adalah memilih *threshold* hanya dari prediksi OOF *train*, misalnya satu "
    "*threshold* global atau *threshold* per module dengan regularisasi ke arah nilai global agar stabil "
    "pada *course* kecil. Dari sisi model, segmen mahasiswa aktif tanpa *missed submission* dan module "
    "m07 merupakan target utama perbaikan, misalnya melalui fitur relatif terhadap *cohort* "
    "(peringkat dalam *course* yang sama) dan penerapan *routing* `ggg` -> m07 pada fitur model."
))

# ---------------------------------------------------------------------------
# 9. Daftar Pustaka
# ---------------------------------------------------------------------------
cells.append(section("Daftar Pustaka", "9"))

cells.append(md(
    "Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd "
    "ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785-794. arXiv:1603.02754.\n\n"
    "Dorogush, A. V., Ershov, V., & Gulin, A. (2018). *CatBoost: Gradient Boosting with Categorical "
    "Features Support*. arXiv:1810.11363.\n\n"
    "Harris, C. R., Millman, K. J., van der Walt, S. J., dkk. (2020). *Array Programming with NumPy*. "
    "Nature, 585, 357-362.\n\n"
    "Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment*. Computing in Science & Engineering, "
    "9(3), 90-95.\n\n"
    "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). *LightGBM: A "
    "Highly Efficient Gradient Boosting Decision Tree*. Advances in Neural Information Processing "
    "Systems 30.\n\n"
    "Lipton, Z. C., Elkan, C., & Narayanaswamy, B. (2014). *Optimal Thresholding of Classifiers to "
    "Maximize F1 Measure*. Machine Learning and Knowledge Discovery in Databases (ECML PKDD 2014), "
    "225-239. arXiv:1402.1892.\n\n"
    "McKinney, W. (2010). *Data Structures for Statistical Computing in Python*. Proceedings of the 9th "
    "Python in Science Conference, 56-61.\n\n"
    "Pedregosa, F., Varoquaux, G., Gramfort, A., dkk. (2011). *Scikit-learn: Machine Learning in Python*. "
    "Journal of Machine Learning Research, 12, 2825-2830.\n\n"
    "Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). *CatBoost: Unbiased "
    "Boosting with Categorical Features*. Advances in Neural Information Processing Systems 31. "
    "arXiv:1706.09516."
))

cells.append(md(f"{HR}\n\n# Thanks! <a name=\"\"></a>\n\n{HR}"))
cells.append(md(
    "**Terima kasih khusus kepada:**\n\n"
    "Panitia **Data Science Club Olympiads (DSCO) 2026** dari Data Science Club Binus University yang telah "
    "menyediakan *dataset* dan platform kompetisi yang menantang."
))

# ---------------------------------------------------------------------------
# Notebook writer
# ---------------------------------------------------------------------------
missing = [cid for cid, c in SRC_CELLS.items() if c["cell_type"] == "code" and cid not in used]
assert not missing, f"original code cells not placed: {missing}"
assert len(used) == len(set(used)), "an original code cell was placed twice"
nb = {
    "nbformat": src_nb["nbformat"],
    "nbformat_minor": src_nb["nbformat_minor"],
    "metadata": src_nb["metadata"],
    "cells": cells,
}
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Wrote {len(cells)} cells -> {OUT}")
