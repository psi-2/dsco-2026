"""Embed reviewed Python into a standalone notebook; no repository imports at runtime."""
import ast
import json
from pathlib import Path
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).with_name('final_train_only.ipynb')
SELECTION=ROOT/'outputs/final/selection.json'


def md(source):
    return dict(cell_type='markdown',id=uuid4().hex[:8],metadata={},source=source)


def code(source):
    return dict(cell_type='code',id=uuid4().hex[:8],metadata={},source=source,
                execution_count=None,outputs=[])


def section(title,anchor):
    return md(f'---\n\n# {title} <a name="{anchor}"></a>\n\n---')


class NotebookSource(ast.NodeTransformer):
    def visit_Import(self,node):return None
    def visit_ImportFrom(self,node):return None
    def visit_Expr(self,node):
        if isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):return None
        if '__file__' in ast.unparse(node):return None
        return self.generic_visit(node)


def embed(path,names=None):
    tree=ast.parse(path.read_text())
    if names is not None:
        tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    tree=NotebookSource().visit(tree)
    tree.body=[n for n in tree.body if not isinstance(n,ast.If)]
    text=ast.unparse(ast.fix_missing_locations(tree))
    text=text.replace("Path('data', p)","(DATA_DIR / p)")
    text=text.replace("pd.read_csv('data/train.csv')","pd.read_csv(DATA_DIR / 'train.csv')")
    text=text.replace("pd.read_csv('data/test.csv')","pd.read_csv(DATA_DIR / 'test.csv')")
    text=text.replace("root = Path('outputs/experiments')","root = EXPERIMENT_DIR")
    # The notebook always rebuilds its own outputs, never reuses prior probabilities.
    text=text.replace("if (out / 'summary.json').exists():\n        print('SKIP completed', out)\n        return",'')
    return text


def build():
    selected=json.loads(SELECTION.read_text())
    cells=[]
    cells.append(md('---\n\n# DSCO 2026: Deteksi Dini Risiko Akademik\n\n'
                    '*Validasi bertingkat dan pembelajaran hanya dari data train panitia.*'))
    cells.append(md('---\n\n## Identitas Tim\n\n'
                    'Identitas tim mengacu pada akun resmi kompetisi. Pemodelan dan evaluasi dijalankan lokal menggunakan data panitia.'))
    cells.append(md('---\n\n## Daftar Isi\n\n1. [Pendahuluan](#1)\n2. [Inisialisasi](#2)\n'
                    '3. [EDA](#3)\n4. [Preprocessing](#4)\n5. [Pemilihan dan evaluasi](#5)\n6. [Submission](#6)'))
    cells.append(section('Pendahuluan','1'))
    cells.append(md('Prediksi `at_risk=1` dibuat dari demografi, asesmen, dan agregat aktivitas empat minggu pertama. '
                    'Metrik utama adalah F1 binary kelas positif: $2TP/(2TP+FP+FN)$. '
                    'Input hanya `train.csv`, `test.csv`, dan `sample_submission.csv`. '
                    'Tidak ada data eksternal, pretrained model, AutoML, atau label test.\n\n'
                    'Test pernah dilihat dalam penelitian terdahulu. Skor 0,783288 adalah evaluasi test historis yang terpapar, '
                    'sedangkan 0,795999 memakai threshold GT dan dikeluarkan dari metode ini. '
                    'Hasil di notebook dihitung ulang dari train, bukan dianggap holdout baru yang sepenuhnya belum pernah dilihat.'))
    cells.append(section('Inisialisasi','2'))
    cells.append(md('Eksekusi menggunakan CPU lokal dan versi paket yang dikunci. '
                    'Seluruh definisi preprocessing dan pelatihan disertakan di notebook; script proyek tidak diimpor. '
                    'Paket dapat dipasang terlebih dahulu dengan daftar versi dalam artefak penyerahan.'))
    cells.append(code('from pathlib import Path\nimport hashlib\nimport json\nimport time\nfrom importlib.metadata import version\n'
                      'import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport lightgbm as lgb\n'
                      'from catboost import CatBoostClassifier\nfrom scipy.special import logit\n'
                      'from sklearn.model_selection import StratifiedGroupKFold\n'
                      'from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score\n'
                      'from sklearn.compose import ColumnTransformer, make_column_selector\n'
                      'from sklearn.impute import SimpleImputer\nfrom sklearn.pipeline import make_pipeline\n'
                      'from sklearn.preprocessing import OneHotEncoder, StandardScaler\n'
                      'from sklearn.neural_network import MLPClassifier\nfrom sklearn.linear_model import LogisticRegression\n'
                      'from IPython.display import display\n'
                      "VERSIONS={p:version(p) for p in ['numpy','pandas','scikit-learn','catboost','lightgbm','scipy','matplotlib']}\n"
                      'print(VERSIONS)'))
    cells.append(code("DATA_DIR=next(p for p in [Path('data'),Path('../data'),Path('.')] if (p/'train.csv').exists())\n"
                      "OUTPUT_DIR=Path('outputs/final_notebook')\nEXPERIMENT_DIR=OUTPUT_DIR/'experiments'\n"
                      "OUTPUT_DIR.mkdir(parents=True,exist_ok=True)\nEXPERIMENT_DIR.mkdir(parents=True,exist_ok=True)\n"
                      "train=pd.read_csv(DATA_DIR/'train.csv')\ntest=pd.read_csv(DATA_DIR/'test.csv')\n"
                      "sample=pd.read_csv(DATA_DIR/'sample_submission.csv')\n"
                      "assert train.shape==(26086,64) and test.shape==(6502,63)\n"
                      "assert 'at_risk' not in test and train.id.is_unique and test.id.is_unique\n"
                      "assert list(sample.columns)==['id','at_risk'] and sample.id.equals(test.id)\n"
                      "print('Train',train.shape,'test',test.shape)\ndisplay(train.head())"))
    cells.append(section('EDA','3'))
    cells.append(md('Pemeriksaan menilai ketidakhadiran tersamar, rumus agregat, cutoff, dan kesulitan segmen. '
                    'Ketidaksamaan volume dengan jumlah minggu menandai blok placeholder. '
                    'Risiko train dibandingkan menurut status aktivitas, bukan ditafsirkan sebagai hubungan sebab akibat.'))
    cells.append(code("weeks=[f'week{i}_interactions' for i in range(1,5)]\n"
                      "missing=~np.isclose(train.interaction_volume,train[weeks].sum(axis=1))\n"
                      "print('Token tersamar:',train.astype(str).isin(['-','?']).sum().loc[lambda s:s.gt(0)].to_dict())\n"
                      "display(train.assign(no_activity=missing).groupby('no_activity').at_risk.agg(['size','mean']))\n"
                      "display(train.groupby('code_module').at_risk.agg(['size','mean']))\n"
                      "print('Duplikat:',train.drop(columns=['id','at_risk']).duplicated(keep=False).sum())\n"
                      "print('Maksimum hari:',train.loc[~missing,['first_activity_day','last_activity_day']].max().to_dict())\n"
                      "exceptions=train[train.has_score.eq(0)&(train.avg_submission_delay.ne(-1)|train.weighted_score_total.ne(4.25))]\n"
                      "print('Pengecualian submission tanpa nilai:',len(exceptions))\n"
                      "display(exceptions[['id','submitted_count','avg_submission_delay','weighted_score_total']])\n"
                      "fig,axes=plt.subplots(1,2,figsize=(11,4))\n"
                      "for y in [0,1]:\n"
                      "    axes[0].plot(range(1,5),np.log1p(train.loc[(~missing)&train.at_risk.eq(y),weeks]).mean(),marker='o',label=f'y={y}')\n"
                      "    axes[1].hist(train.loc[train.at_risk.eq(y),'avg_score'],bins=30,alpha=.5,label=f'y={y}')\n"
                      "axes[0].set_title('Rerata log1p volume mingguan');axes[0].legend()\n"
                      "axes[1].set_title('Nilai mentah dengan placeholder');axes[1].legend()\nplt.tight_layout();plt.show()"))
    cells.append(md('#### Insights\n\n> Blok aktivitas placeholder berbeda dari aktivitas sungguhan; '
                    'hari ke-28 teramati. Informasi submission tetap mungkin tersedia ketika nilai belum ada. '
                    'Motif mingguan adalah representasi agregat yang tersedia; urutan klik individual tidak dapat direkonstruksi.'))
    cells.append(section('Preprocessing','4'))
    cells.append(md('Normalisasi kategori bersifat deterministik. Perbaikan GGG→M07 merupakan inferensi dari signature fitur, '
                    'bukan pemetaan berdasarkan target test. Rank cohort, imputasi, encoding, dan scaling yang digunakan '
                    'dipelajari hanya dari train fold. Definisi berikut juga mencakup model pembanding dan evaluasi nested.'))
    cells.append(code(embed(ROOT/'src/train_only.py')))
    cells.append(code("cleaned=features(train,'clean')\n"
                      "display(pd.DataFrame({'raw_missing':train[['active_days','avg_score','avg_submission_delay']].isna().sum(),\n"
                      "                      'clean_missing':cleaned[['active_days','avg_score','avg_submission_delay']].isna().sum()}))\n"
                      "display(pd.concat([train[['id','active_days','avg_score']].head(),cleaned[['active_days','avg_score']].head().add_suffix('_after')],axis=1))\n"
                      "folds,groups=splits(train,42)\na,b=folds[0]\nprep=FoldFeatures('clean_rank').fit(train.iloc[a])\n"
                      "batch=prep.transform(train.iloc[b],'cat');single=prep.transform(train.iloc[b[:1]],'cat')\n"
                      "assert np.allclose(batch.filter(like='_cohort_pct').iloc[:1],single.filter(like='_cohort_pct'),equal_nan=True)\n"
                      "assert not np.isinf(batch.select_dtypes('number').to_numpy()).any()\nprint('Verifikasi preprocessing lulus')"))
    cells.append(section('Pemilihan dan evaluasi','5'))
    cells.append(md('Outer 5-fold mengelompokkan fitur identik dan menyeimbangkan cohort×target. '
                    'Inner 3-fold memilih threshold; label outer validation tidak memilih threshold atau jumlah trees. '
                    'Model memakai budget tetap dan semua training berlangsung berurutan. '
                    'Dua seed eksplorasi serta satu seed konfirmasi dilaporkan terpisah. '
                    'Pemilihan keluarga model tetap berdasarkan train CV; bias seleksi dan paparan test historis tetap menjadi keterbatasan.'))
    cells.append(code(f'SELECTION={selected!r}\n'
                      "BASELINE=('cat','raw',True)\n"
                      "COMPONENTS=[tuple(c) for c in SELECTION['components']]\n"
                      "SEEDS=SELECTION['seeds']\n"
                      "runs={}\n"
                      "for seed in SEEDS:\n"
                      "    ablations=[tuple(c) for c in SELECTION.get('ablation_components',[])] if seed in [42,137] else []\n"
                      "    for kind,mode,legacy in dict.fromkeys([BASELINE]+COMPONENTS+ablations):\n"
                      "        name=f'{kind}_{mode}_{seed}'+('_legacy' if legacy else '')\n"
                      "        runs[name]=run_nested(train,test,kind,mode,seed,EXPERIMENT_DIR/name,legacy)"))
    cells.append(code(embed(ROOT/'eda/16_calibration_blend.py',{'PooledCalibration','derive'})))
    cells.append(code("for seed in SEEDS:\n"
                      "    if SELECTION.get('derived_name'):\n"
                      "        bases=[f'{kind}_{mode}'+('_legacy' if legacy else '') for kind,mode,legacy in COMPONENTS]\n"
                      "        derive(seed,bases,SELECTION['derived_name'],SELECTION.get('strength'),SELECTION.get('route'))\n"
                      "        name=f\"{SELECTION['derived_name']}_{seed}\"\n"
                      "        runs[name]=json.loads((EXPERIMENT_DIR/name/'summary.json').read_text())\n"
                      "evaluation=pd.DataFrame([dict(name=n,seed=r['seed'],f1=r['segments']['all']['f1'],\n"
                      "    precision=r['segments']['all']['precision'],recall=r['segments']['all']['recall'],\n"
                      "    auc=r['segments']['all']['auc'],hard_f1=r['segments']['hard']['f1'],m07_f1=r['segments']['m07']['f1']) for n,r in runs.items()])\n"
                      "display(evaluation)\nevaluation.to_csv(OUTPUT_DIR/'evaluation.csv',index=False)\n"
                      "evaluation.set_index('name')[['f1','hard_f1','m07_f1']].plot.barh(figsize=(11,6))\nplt.tight_layout();plt.show()"))
    cells.append(md('#### Insights\n\n> Skor evaluasi menggunakan keputusan threshold dari inner fold. '
                    'Threshold untuk inferensi final akan dipelajari dari OOF seluruh train; F1 setelah pemilihan threshold '
                    'pada OOF yang sama hanya merupakan skor kalibrasi. Nilai private leaderboard belum tersedia.'))
    cells.append(section('Submission','6'))
    cells.append(md('Satu model final dilatih dari awal pada seluruh train dengan seed 42. '
                    'Satu threshold global dipelajari dari probabilitas OOF train pada pembagian seed 42. '
                    'CSV disusun mengikuti urutan ID sample submission dan dihash. '
                    'Notebook membangun ulang seluruh probabilitas; unggahan Kaggle dilakukan terpisah melalui CLI.'))
    cells.append(code("chosen=[]\n"
                      "for seed in SEEDS:\n"
                      "    if SELECTION.get('derived_name'):name=f\"{SELECTION['derived_name']}_{seed}\"\n"
                      "    else:\n"
                      "        kind,mode,legacy=COMPONENTS[0]\n"
                      "        name=f'{kind}_{mode}_{seed}'+('_legacy' if legacy else '')\n"
                      "    chosen.append(EXPERIMENT_DIR/name)\n"
                      "assert SELECTION['inference']=='full_train_single' and len(COMPONENTS)==1\n"
                      "calibration_path=chosen[SEEDS.index(SELECTION['calibration_cv_seed'])]\n"
                      "p_oof=pd.read_csv(calibration_path/'oof.csv').probability.to_numpy()\n"
                      "kind,mode,legacy=COMPONENTS[0]\n"
                      "p_test,_=fit_predict(train,test,None,kind,mode,SELECTION['inference_model_seed'],legacy)\n"
                      "assert np.isfinite(p_test).all() and ((p_test>=0)&(p_test<=1)).all()\n"
                      "final_threshold=threshold(train.at_risk.to_numpy(),p_oof)\n"
                      "print('Threshold train:',final_threshold,'F1 kalibrasi:',f1_score(train.at_risk,p_oof>=final_threshold))\n"
                      "submission=pd.DataFrame({'id':test.id,'at_risk':(p_test>=final_threshold).astype(int)})\n"
                      "submission=sample[['id']].merge(submission,on='id',how='left',validate='one_to_one',sort=False)\n"
                      "assert len(submission)==6502 and submission.id.equals(sample.id)\n"
                      "assert submission.notna().all().all() and set(submission.at_risk.unique())<={0,1}\n"
                      "csv=submission.to_csv(index=False,lineterminator='\\n')\n"
                      "sha=hashlib.sha256(csv.encode()).hexdigest()\n"
                      "(OUTPUT_DIR/'submission.csv').write_text(csv)\n"
                      "pd.DataFrame({'id':train.id,'probability':p_oof}).to_csv(OUTPUT_DIR/'oof_probabilities.csv',index=False)\n"
                      "pd.DataFrame({'id':test.id,'probability':p_test}).to_csv(OUTPUT_DIR/'test_probabilities.csv',index=False)\n"
                      "manifest=dict(selection=SELECTION,threshold=final_threshold,versions=VERSIONS,submission_sha256=sha,\n"
                      "    input_sha256={p:hashlib.sha256((DATA_DIR/p).read_bytes()).hexdigest() for p in ['train.csv','test.csv','sample_submission.csv']})\n"
                      "(OUTPUT_DIR/'manifest.json').write_text(json.dumps(manifest,indent=2))\n"
                      "print('SHA256:',sha)\n"
                      "if SELECTION.get('expected_sha256'):assert sha==SELECTION['expected_sha256']\n"
                      "display(submission.head())"))
    cells.append(md('Keterbatasan: label test pernah dilihat pada penelitian terdahulu; ini bukan holdout baru. '
                    'Model final memakai seluruh train, sedangkan model CV memakai subset train; ukuran training berbeda. '
                    'Pemeriksaan beberapa seed tidak menghilangkan ketidakpastian private leaderboard. '
                    'Kenaikan di atas 0,80 hanya dapat diklaim bila ada bukti evaluasi yang sesuai.\n\n'
                    'Dasar pemisahan seleksi dan evaluasi: [nested CV scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html). '
                    'Dasar sensitivitas F1 terhadap threshold: [Lipton dkk., 2014](https://arxiv.org/abs/1402.1892).'))
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
            language_info=dict(name='python',version='3.13.17')),cells=cells)
    OUT.write_text(json.dumps(nb,ensure_ascii=False,indent=1))
    print(f'Wrote {len(cells)} cells -> {OUT}')


if __name__=='__main__':build()
