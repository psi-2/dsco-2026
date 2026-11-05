"""Generate presentation tables and figures from archived observations, not typed scores."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def run():
    out=Path('outputs/eda/21_presentation');out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(Path('outputs/final/manifest.json').read_text())
    selection=manifest['selection'];name=selection['name']
    ledger_path=Path('outputs/submissions/ledger.json')
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    public_note=(f"Submission {ledger[-1]['ref']} selesai, public F1 {ledger[-1]['public_score']:.5f}; "
                 "1 dari 3 submission hari ini digunakan. Private belum tersedia. "
                 "Tidak ada perubahan metode setelah skor public dibaca." if ledger else
                 'Hasil public belum dicatat. Konfigurasi dipilih hanya dari train.')
    po=pd.read_csv('outputs/final/oof_probabilities.csv').probability
    pt=pd.read_csv('outputs/final/test_probabilities.csv').probability
    distribution=pd.DataFrame({label:dict(mean=p.mean(),std=p.std(),q01=p.quantile(.01),
        q50=p.quantile(.5),q99=p.quantile(.99),positive_rate=(p>=manifest['threshold']).mean())
        for label,p in [('train_oof',po),('test_full_train_model',pt)]}).T
    distribution.to_csv(out/'probability_distribution.csv')
    fig,ax=plt.subplots(figsize=(8,4))
    ax.hist(po,bins=50,alpha=.5,density=True,label='Train OOF');ax.hist(pt,bins=50,alpha=.5,density=True,label='Test full-train model')
    ax.axvline(manifest['threshold'],ls='--',color='black');ax.legend();ax.set_xlabel('Probability at_risk=1')
    fig.tight_layout();fig.savefig(out/'probability_distribution.png',dpi=150);plt.close(fig)
    metrics=pd.read_csv('outputs/eda/17_compare_results/metrics.csv')
    def label(row):
        s=str(int(row.seed));return row['name'].replace('_'+s,'')
    metrics['method']=metrics.apply(label,axis=1)
    main=metrics[metrics.seed.isin([42,137])]
    table=main.groupby('method').agg(n=('seed','size'),f1=('all_f1','mean'),
        f1_std=('all_f1',lambda values:float(np.std(values,ddof=0))),precision=('all_precision','mean'),recall=('all_recall','mean'),
        auc=('all_auc','mean'),hard_f1=('hard_f1','mean'),m07_f1=('m07_f1','mean'),seconds=('seconds','mean'))
    table=table.sort_values('f1',ascending=False)
    table.to_csv(out/'ablation.csv')
    screening=table[table.n.lt(2)].copy()
    table=table[table.n.ge(2)]
    order=table.sort_values('f1')
    fig,ax=plt.subplots(figsize=(10,max(5,.32*len(order))))
    ax.errorbar(order.f1,range(len(order)),xerr=order.f1_std.fillna(0),fmt='o',color='#346b91',capsize=3)
    ax.set_yticks(range(len(order)),order.index);ax.set_xlabel('Nested evaluation F1 (mean +/- SD of two seeds)')
    ax.grid(axis='x',alpha=.25);fig.tight_layout();fig.savefig(out/'ablation.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    p=Path(manifest['source_runs'][0]);o=pd.read_csv(p/'oof.csv')
    ConfusionMatrixDisplay(confusion_matrix(o.y,o.prediction)).plot(ax=axes[0],colorbar=False,cmap='Blues')
    axes[0].set_title(f'Nested predictions, seed {selection["seeds"][0]}')
    selected=metrics[metrics.method.eq(name)].sort_values('seed')
    for c in ['all_f1','hard_f1','m07_f1']:
        axes[1].plot(selected.seed.astype(str),selected[c],marker='o',label=c)
    axes[1].legend();axes[1].set_title('Selected method across split/model seeds');axes[1].grid(alpha=.25)
    fig.tight_layout();fig.savefig(out/'evaluation.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(13,6));ax.set(xlim=(0,13),ylim=(0,6));ax.axis('off')
    boxes=[(0.3,4.2,'CSV panitia\ntrain / test / sample'),(4.6,4.2,'Normalisasi kategori\naturan placeholder terpilih'),
           (8.9,4.2,'Outer 5-fold grouped\ncohort x target'),(8.9,1.3,'Inner 3-fold\ntrain / validation'),
           (4.6,1.3,'Fitur fit di train fold\nmodel dari nol'),(0.3,1.3,'Threshold inner, evaluasi outer\nFit full train, threshold OOF\nCSV final dan SHA256')]
    for x,y,text in boxes:
        ax.add_patch(FancyBboxPatch((x,y),3.7,1.2,boxstyle='round,pad=.1',facecolor='#e6eff5',edgecolor='#346b91'))
        ax.text(x+1.85,y+.6,text,ha='center',va='center',fontsize=11)
    for a,b in [((4.0,4.8),(4.5,4.8)),((8.3,4.8),(8.8,4.8)),((10.75,4.1),(10.75,2.6)),
                ((8.8,1.9),(8.4,1.9)),((4.5,1.9),(4.1,1.9))]:
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=1.6,color='#346b91'))
    ax.text(6.5,.35,f'Metode: {name}. Pemilihan model dan threshold menggunakan train.',ha='center',fontsize=12)
    fig.tight_layout();fig.savefig(out/'flow.png',dpi=150);fig.savefig(out/'flow.svg');plt.close(fig)
    rows=['| Metode | F1 evaluasi | SD seed | AUC | F1 sulit | F1 M07 |',
          '|---|---:|---:|---:|---:|---:|']
    for key,r in table.iterrows():
        rows.append(f'| {key} | {r.f1:.6f} | {r.f1_std:.6f} | {r.auc:.6f} | {r.hard_f1:.6f} | {r.m07_f1:.6f} |')
    text=f'''# Bahan presentasi final DSCO 2026

## 1. Masalah dan metrik

Deteksi risiko akademik dari empat minggu pertama, dengan F1 binary kelas
`at_risk=1`. Target penelitian adalah generalisasi ke private leaderboard,
bukan pencocokan label test. Dataset panitia: 26.086 train dan 6.502 test.

## 2. Masalah data yang terukur

- 3.737 baris train mempunyai satu blok aktivitas placeholder; risiko train 95,21%.
- Nilai tidak tersedia pada 10.046 baris; sembilan baris tetap menyimpan informasi
  submission di luar placeholder. Karena itu delay/count tidak dihapus otomatis.
- Empat pasangan fitur identik dikelompokkan agar tidak menyeberang fold.
- Hari 28 teramati; agregat tidak mengungkap urutan klik atau aktivitas harian.
- GGG→M07 merupakan inferensi berdasarkan signature fitur, bukan GT test.

Tampilkan `outputs/eda/13_question_audit/audit.png` dan contoh sebelum/sesudah.

## 3. Ide dan alur

Metode terpilih: **{name}**. Kontribusi yang dapat dipertanggungjawabkan adalah
aturan data yang eksplisit, statistik fold-local, pemisahan threshold dari
evaluasi, dan pemeriksaan segmen sulit. Tidak diklaim sebagai algoritme baru.
Motif, partial pooling, dan expert diuji sebagai hipotesis yang dapat ditolak.

![Alur metode](../outputs/eda/21_presentation/flow.png)

## 4. Validasi dan ablation

Outer 5-fold StratifiedGroupKFold, inner 3-fold untuk threshold. Semua kandidat
memakai fold/seed sama; tidak early stopping pada outer validation. Seed 42/137
untuk perbandingan; 20261031 untuk konfirmasi. Perbandingan 345 vs 500 trees
adalah perubahan pipeline; ablation preprocessing CatBoost memakai 500 trees
yang sama agar efek trees tidak diklaim sebagai efek cleaning/rank.

{chr(10).join(rows)}

Screening satu seed (tidak cukup untuk promosi):
{screening[['f1','hard_f1','m07_f1']].to_string() if len(screening) else 'Tidak ada.'}

Error bar merupakan variasi dua seed, bukan interval kepercayaan generalisasi.
SD menggunakan ddof=0. Inferensi final melatih satu model pada seluruh train;
threshold berasal dari OOF seed 42, dan seed lain hanya memeriksa stabilitas.
Interval bootstrap berpasangan tersimpan di
`outputs/eda/17_compare_results/paired_vs_baseline.csv`; beberapa interval mencakup
nol, sehingga kenaikan kecil tidak diklaim pasti atau signifikan.

![Ablation](../outputs/eda/21_presentation/ablation.png)

## 5. Hasil terpilih

- F1 evaluasi nested per seed: {manifest['nested_f1_per_seed']}.
- Rerata F1: {manifest['nested_f1_mean']:.6f}; SD seed: {manifest['nested_f1_seed_std']:.6f}.
- Threshold inferensi dihitung dari OOF train: {manifest['threshold']:.6f}.
- F1 sesudah pemilihan threshold pada OOF yang sama adalah skor kalibrasi,
  bukan pengganti skor nested di atas.
- CSV: 6.502 baris `id,at_risk`, SHA256 `{manifest['submission_sha256']}`.

![Evaluasi](../outputs/eda/21_presentation/evaluation.png)

{public_note}
Hasil dan status diarsipkan di `outputs/submissions/ledger.json`.
Nilai public tidak digunakan untuk memilih fitur, metode, atau threshold.

## 6. Keterbatasan dan hal yang tidak diklaim

Test pernah dilihat dalam pekerjaan terdahulu. Skor 0,783288 adalah evaluasi test
historis; 0,795999 memakai threshold GT dan tidak digunakan. Public historis
akun 0,80150 belum memiliki artefak yang dapat diaudit. Laporan pengguna tentang
top-1 0,99902 memakai GT belum diverifikasi. Semua angka itu berbeda dari CV baru.

Belum ada bukti bahwa F1 murni di atas 0,80 tercapai atau mustahil tercapai.
Kesamaan hasil beberapa model tidak membuktikan ceiling. Pemilihan kandidat
berdasarkan CV tetap mempunyai bias seleksi; seed tambahan bukan holdout baru.
Presentation holdout menguji perpindahan cohort, bukan distribusi utama test
yang memiliki cohort sama. Data tidak menyediakan identitas mahasiswa untuk
menjamin pemisahan orang lintas presentation.

Stress test presentation menghasilkan F1 pooled 0,760041 dan AUC 0,822887;
F1 P11/P12/P21/P22 masing-masing 0,779571 / 0,743127 / 0,781128 / 0,747400.
Hasil ini dihitung tanpa label presentation yang di-hold-out untuk pemilihan
threshold; log dan gambar berada di `outputs/eda/18_presentation_stress/`.

## 7. Pertanyaan juri yang perlu dijawab

Mengapa threshold bukan 0,5? Karena fungsi tujuan F1 berbeda dari akurasi;
threshold dipilih melalui inner validation. Mengapa tidak threshold bebas per
course? Itu menambah varians dan tidak didukung evaluasi train yang stabil.
Mengapa model sederhana? Komponen tambahan hanya dipakai jika kontribusinya
konsisten, termasuk pada segmen sulit dan M07.

Dasar metodologi: [nested CV scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
dan [Lipton dkk., 2014](https://arxiv.org/abs/1402.1892). Literatur hanya digunakan
untuk dasar metode, tidak sebagai dataset pelatihan atau sumber label.
'''
    Path('docs/presentation.md').write_text(text)
    print('Wrote docs/presentation.md and',out)


if __name__=='__main__':run()
