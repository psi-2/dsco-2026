import json
import sys
from pathlib import Path
from uuid import uuid4

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT = Path(__file__).parent / "dsco_at_risk.ipynb"
HR  = "---"
TUNED = Path(__file__).resolve().parents[1] / "outputs" / "eda" / "11_tune"


def params_src(name: str) -> str:
    # tuned params from eda/11_tune.py; thread counts are set at runtime in the notebook
    p = json.loads((TUNED / f"{name.lower()}.json").read_text())
    p = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in p.items() if k not in ("n_jobs", "thread_count")}
    return f"    {name} = {p!r}\n"

def md(source: str) -> dict:
    return {"cell_type": "markdown", "id": uuid4().hex[:8], "metadata": {}, "source": source}

def code(source: str) -> dict:
    return {
        "cell_type": "code", "execution_count": None, "id": uuid4().hex[:8],
        "metadata": {}, "outputs": [], "source": source,
    }

def section(title: str, anchor: str) -> dict:
    return md(
        f"{HR}\n\n"
        f"# {title} <a name=\"{anchor}\"></a>\n\n"
        f"{HR}"
    )

cells = []

# ---------------------------------------------------------------------------
# Banner (3 cells)
# ---------------------------------------------------------------------------
cells.append(md(
    f"{HR}\n\n"
    "# DSCO 2026: Beyond the Data Horizon\n\n"
    "*Early prediction of at-risk students from the first four weeks of a course, "
    "using demographic, assessment, and online activity data.*"
))

cells.append(md(
    f"{HR}\n\n"
    "## Team Name\n\n"
    "- Member 1\n"
    "- Member 2\n"
    "- Member 3"
))

cells.append(md(
    f"{HR}\n\n"
    "## Table of Contents\n\n"
    "1. [**Introduction**](#1)\n"
    "2. [**Initialization**](#2)\n"
    "3. [**Exploratory Data Analysis**](#3)\n"
    "4. [**Preprocessing**](#4)\n"
    "5. [**Preprocessing Verification**](#5)\n"
    "6. [**Model Selection**](#6)\n"
    "7. [**Evaluation**](#7)\n"
    "8. [**Submission**](#8)\n"
))

# ---------------------------------------------------------------------------
# Section 1: Introduction
# ---------------------------------------------------------------------------
cells.append(section("Introduction", "1"))

cells.append(md(
    "## Overview\n\n"
    "*Universities lose students to dropout and failure, and the cost of an intervention "
    "grows the later a struggling student is identified. This competition restricts every "
    "feature to the first four weeks of a course, so a model has to flag risk while there "
    "is still time to help.*"
))

cells.append(md(
    "## Aim\n\n"
    "*The notebook builds a binary classifier that predicts `at_risk` for each student-course "
    "registration. The goal is the highest F1 score on the hidden test set, with a validation "
    "protocol whose estimate stays stable between the public (30%) and private (70%) splits.*"
))

cells.append(md(
    "## Metric\n\n"
    "***F1 Score** is the harmonic mean of precision and recall on the positive (at-risk) class. "
    "It rewards a model that finds most at-risk students without flooding the list with false "
    "alarms, and it depends on the decision threshold, so the threshold is tuned on "
    "out-of-fold predictions rather than fixed at 0.5.*\n\n"
    "$$F_1 = 2 \\times \\frac{\\text{precision} \\times \\text{recall}}{\\text{precision} + \\text{recall}}$$"
))

cells.append(md(
    "## Dataset\n\n"
    "*Data sourced from the DSCO 2026 Kaggle competition organised by Data Science Club "
    "Binus University.*\n\n"
    "*The training set contains 26,086 registrations (52.7% at risk) and the test set "
    "contains 6,502. Each row describes one student in one module presentation.*\n\n"
    "*The dataset is used to train and validate a gradient-boosted tree ensemble.*\n\n"
    "**Attributes**\n\n"
    "1.  `code_module`, `code_presentation` : Anonymised course and intake\n"
    "2.  `gender`, `region`, `highest_education`, `imd_band`, `age_band`, `disability` : Demographics\n"
    "3.  `num_of_prev_attempts`, `studied_credits`, `registration_days_from_start` : Enrolment context\n"
    "4.  `assessments_due_*`, `submitted_*`, `*_score*`, `*_submission_delay*`, `has_score` : Assessment activity up to week 4\n"
    "5.  `interaction_volume`, `active_days`, `week1..4_interactions`, `*_activity_day` : Online learning activity in days 0-28\n\n"
    "**Target**\n"
    " `at_risk`       : Academic risk (0: Not at risk, 1: At risk)"
))

cells.append(md(
    "## Approach: Gradient-Boosted Tree Ensemble\n\n"
    "*LightGBM, XGBoost, and CatBoost are gradient-boosted decision tree libraries, which remain "
    "the strongest model family for medium-sized tabular data. They handle missing values "
    "natively, need no scaling, and capture the threshold-style interactions between engagement "
    "and assessment features.*\n\n"
    "*The EDA uncovered median-imputed placeholder blocks, a test-only module label (`GGG`), and "
    "a casing mismatch in `highest_education`. The preprocessing reverses all three before "
    "training. Each model is trained with 5-fold stratified cross-validation over three seeds, and "
    "the out-of-fold probabilities are blended and thresholded for F1.*\n\n"
    "```\n"
    "raw csv\n"
    "    |\n"
    "    +-- clean(): label fixes, placeholder -> NaN + flags, ordinal encodings\n"
    "    +-- add_features(): recency, ratios, cohort-relative ranks\n"
    "         |\n"
    "    LightGBM  XGBoost  CatBoost   (5-fold x 3 seeds each)\n"
    "         |\n"
    "    probability blend -> OOF-tuned threshold -> at_risk\n"
    "```\n\n"
    "*Folds are stratified on cohort x target so every fold keeps the same course mix and "
    "class balance as the test set.*"
))

# ---------------------------------------------------------------------------
# Section 2: Initialization
# ---------------------------------------------------------------------------
cells.append(section("Initialization", "2"))

cells.append(md(
    "## Environment Setup\n\n"
    "The notebook targets a Kaggle `GPU T4 x2` session. XGBoost and CatBoost train on the GPUs "
    "while LightGBM uses the CPU. Setting `Settings.USE_GPU = False` runs the same code on CPU only. "
    "Recorded runtime: the full run takes approximately 25 minutes on the following GPU."
))

cells.append(code("!nvidia-smi"))

cells.append(md("The following cell installs all libraries used in this notebook."))

cells.append(code(
    "%pip install -q numpy pandas matplotlib seaborn scipy scikit-learn lightgbm xgboost catboost"
))

cells.append(md("## Import Libraries"))

cells.append(code(
    "import os\n"
    "import random\n"
    "import warnings\n"
    "from pathlib import Path\n"
    "\n"
    "import numpy as np\n"
    "import pandas as pd\n"
    "import matplotlib.pyplot as plt\n"
    "import seaborn as sns\n"
    "import lightgbm as lgb\n"
    "import xgboost as xgb\n"
    "from catboost import CatBoostClassifier\n"
    "from scipy.stats import ks_2samp\n"
    "from sklearn.compose import ColumnTransformer\n"
    "from sklearn.impute import SimpleImputer\n"
    "from sklearn.linear_model import LogisticRegression\n"
    "from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score\n"
    "from sklearn.model_selection import StratifiedKFold, cross_val_predict\n"
    "from sklearn.pipeline import make_pipeline\n"
    "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n"
    "\n"
    "warnings.filterwarnings('ignore')\n"
    "plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': 0.3, 'font.size': 9})\n"
    "pd.set_option('display.max_columns', 80)\n"
    "pd.set_option('display.width', 200)"
))

cells.append(md("## Seed Everything"))

cells.append(code(
    "def seed_everything(seed: int = 42):\n"
    "    random.seed(seed)\n"
    "    os.environ['PYTHONHASHSEED'] = str(seed)\n"
    "    np.random.seed(seed)\n"
    "\n"
    "seed_everything(42)"
))

cells.append(md(
    "## Settings\n\n"
    "All paths, hyperparameters, and environment flags are centralised here. "
    "The data directory is discovered by searching `/kaggle/input` for `train.csv`, so the "
    "notebook runs regardless of the competition slug, and falls back to `../data` locally."
))

cells.append(code(
    "class Settings:\n"
    "    SEED       = 42\n"
    "    TARGET     = 'at_risk'\n"
    "    _ON_KAGGLE = Path('/kaggle/input').exists()\n"
    "\n"
    "    DATA_DIR   = (\n"
    "        next(Path('/kaggle/input').rglob('train.csv')).parent\n"
    "        if _ON_KAGGLE else Path('../data')\n"
    "    )\n"
    "    OUTPUT_DIR = Path('/kaggle/working') if _ON_KAGGLE else Path('../outputs')\n"
    "    FIG_DIR    = OUTPUT_DIR / 'figures'\n"
    "\n"
    "    USE_GPU    = _ON_KAGGLE\n"
    "    N_FOLDS    = 5\n"
    "    SEEDS      = (0, 1, 2)\n"
    "\n"
    + params_src("LGB") + params_src("XGB") + params_src("CAT") +
    "\n"
    "CFG = Settings()\n"
    "CFG.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n"
    "CFG.FIG_DIR.mkdir(parents=True, exist_ok=True)\n"
    "print('data dir:', CFG.DATA_DIR, '| gpu:', CFG.USE_GPU)"
))

cells.append(md(
    "## Load Dataset\n\n"
    "The three competition files are read as-is. No cleaning happens here, so the EDA below sees "
    "the raw data exactly as delivered."
))

cells.append(code(
    "train = pd.read_csv(CFG.DATA_DIR / 'train.csv')\n"
    "test  = pd.read_csv(CFG.DATA_DIR / 'test.csv')\n"
    "sub   = pd.read_csv(CFG.DATA_DIR / 'sample_submission.csv')\n"
    "\n"
    "print(f'Train: {train.shape}  Test: {test.shape}  Sample submission: {sub.shape}')"
))

# ---------------------------------------------------------------------------
# Section 3: EDA
# ---------------------------------------------------------------------------
cells.append(section("Exploratory Data Analysis", "3"))

cells.append(md(
    "The EDA moves from the obvious to the hidden. It starts with the target and schema, then checks "
    "whether train and test speak the same categorical language, and ends by exposing imputed "
    "placeholder blocks that are invisible in summary statistics."
))

cells.append(md(
    "## Target and Schema\n\n"
    "The class balance decides whether resampling is needed, and the cardinality table reveals "
    "constant columns and hidden missing-value tokens that `isna()` does not catch."
))

cells.append(code(
    "TARGET = CFG.TARGET\n"
    "print(train[TARGET].value_counts(normalize=True).round(4))\n"
    "\n"
    "tokens = ['-', '?']\n"
    "schema = pd.DataFrame({\n"
    "    'dtype': train.dtypes.astype(str),\n"
    "    'n_unique': train.nunique(),\n"
    "    'nan_share': train.isna().mean(),\n"
    "    'token_share': train.astype(str).isin(tokens).mean(),\n"
    "    'top_share': train.apply(lambda s: s.value_counts(normalize=True).iloc[0]),\n"
    "}).drop(index=['id', TARGET])\n"
    "print(schema[(schema.token_share > 0) | (schema.top_share > 0.9)].round(4))\n"
    "\n"
    "fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))\n"
    "train[TARGET].value_counts().sort_index().plot.bar(ax=ax[0], color=['#4C78A8', '#E45756'], rot=0)\n"
    "ax[0].set_title('Target distribution')\n"
    "codes = {m: i for i, m in enumerate(sorted(pd.concat([train, test]).code_module.unique()))}\n"
    "ax[1].scatter(train.id, train.code_module.map(codes), s=1, alpha=0.3, label='train')\n"
    "ax[1].scatter(test.id, test.code_module.map(codes), s=1, alpha=0.3, c='r', label='test')\n"
    "ax[1].set_yticks(list(codes.values()), list(codes.keys()))\n"
    "ax[1].set_title('code_module vs id'); ax[1].legend()\n"
    "plt.tight_layout(); plt.show()"
))

cells.append(md(
    "#### Insights\n\n"
    "> The target is close to balanced (52.7% at risk), so no resampling is needed. F1 still "
    "depends on the threshold, which is tuned later on out-of-fold predictions.\n\n"
    "> No column has `NaN`, yet `imd_band` (14%) and `highest_education` (1%) hide missing values "
    "behind the tokens `-` and `?`. `submitted_Assessment_1` and `submitted_Assessment_2` are constant, and "
    "several score columns have a single dominant value, which is the first hint of imputation.\n\n"
    "> The ids are sorted by module, and test ids continue after train. The id carries no information "
    "beyond the sort order, so it is excluded from the features."
))

cells.append(md(
    "## Categorical Consistency Between Train and Test\n\n"
    "A category that exists only in test reaches the model as an unseen level. This cell lists "
    "such levels and checks whether the test-only module `GGG` matches an existing module through "
    "its presentation-length signature."
))

cells.append(code(
    "cat_cols = ['code_module', 'code_presentation', 'gender', 'region', 'highest_education',\n"
    "            'imd_band', 'age_band', 'disability']\n"
    "for c in cat_cols:\n"
    "    a, b = set(train[c]), set(test[c])\n"
    "    if a != b:\n"
    "        print(f'{c:18s} only_test={sorted(b - a)} only_train={sorted(a - b)}')\n"
    "\n"
    "both = pd.concat([train.assign(split='train'), test.assign(split='test')], ignore_index=True)\n"
    "signature = (both.groupby(['code_module', 'code_presentation'])\n"
    "                 .agg(length=('module_presentation_length', lambda s: sorted(s.unique())),\n"
    "                      due_A1=('assessments_due_Assessment_1', 'max'),\n"
    "                      due_A2=('assessments_due_Assessment_2', 'max'),\n"
    "                      n=('id', 'size'))\n"
    "                 .unstack('code_presentation'))\n"
    "print(signature['length'])\n"
    "print('\\nM07 vs GGG activity means:')\n"
    "print(both[both.code_module.isin(['M07', 'GGG'])]\n"
    "      .groupby('code_module')[['interaction_volume', 'active_days', 'has_score']].mean().round(2))"
))

cells.append(md(
    "The signature evidence is confirmed with a classifier: a LightGBM model trained to predict "
    "`code_module` from all numeric features on train is applied to the `GGG` rows. If `GGG` is "
    "an existing module under a different name, the model will assign it to that module."
))

cells.append(code(
    "num_cols = [c for c in train.columns if train[c].dtype.kind in 'if' and c not in ('id', TARGET)]\n"
    "pres = lambda d: pd.Categorical(d.code_presentation, categories=sorted(train.code_presentation.unique())).codes\n"
    "module_clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, verbose=-1, random_state=0)\n"
    "module_clf.fit(train[num_cols].assign(pres=pres(train)), train.code_module)\n"
    "ggg = test[test.code_module == 'GGG']\n"
    "print('predicted module for GGG rows:',\n"
    "      pd.Series(module_clf.predict(ggg[num_cols].assign(pres=pres(ggg)))).value_counts().to_dict())\n"
    "print('A level variants:', {c: both.loc[both.highest_education.str.lower() == 'a level', c].value_counts().to_dict()\n"
    "                            for c in ['highest_education']})"
))

cells.append(md(
    "#### Insights\n\n"
    "> `GGG` appears only in test (372 rows) and shares M07's exact presentation lengths (261/241/269) "
    "and assessment layout. The module classifier assigns about 91% of its rows to M07. In the test "
    "id stream, `GGG` is interleaved row by row with M07, so roughly two thirds of M07 test rows were "
    "renamed. `GGG` is mapped back to M07.\n\n"
    "> `highest_education` is spelled `A Level` in train and `A level` in test, which affects 44% of "
    "test rows. One train row (id 24112) is labelled M05 but carries M07's presentation length and "
    "sits inside the M07 id block, so it is relabelled.\n\n"
    "> `region` mixes `Region1`, `Region 3`, and `region2`. Each region uses one spelling, so this is "
    "cosmetic, but the levels are normalised to make the pipeline robust."
))

cells.append(md(
    "## Target Rate per Category\n\n"
    "The at-risk rate per level, with Wilson 95% intervals, shows which demographics carry signal "
    "and whether the two missing tokens of `imd_band` behave alike."
))

cells.append(code(
    "fig, axes = plt.subplots(2, 4, figsize=(18, 7.5))\n"
    "for c, ax in zip(cat_cols, axes.ravel()):\n"
    "    g = train.groupby(c)[TARGET].agg(['mean', 'size'])\n"
    "    p, n, z = g['mean'], g['size'], 1.96\n"
    "    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)\n"
    "    ax.errorbar(range(len(g)), p, yerr=half, fmt='o', capsize=3)\n"
    "    ax.set_xticks(range(len(g)), g.index, rotation=60, ha='right')\n"
    "    ax.axhline(train[TARGET].mean(), ls='--', c='k'); ax.set_title(c)\n"
    "plt.tight_layout(); plt.show()\n"
    "print(train.groupby('imd_band')[TARGET].agg(['mean', 'size']).round(3).T)"
))

cells.append(md(
    "#### Insights\n\n"
    "> Risk falls monotonically with `imd_band` (65% in the most deprived decile, 42% in the least), so "
    "an ordinal encoding preserves the signal. The two missing tokens behave differently: `-` has "
    "60% risk and `?` has 34%. They are kept as separate levels instead of being merged into one "
    "missing category.\n\n"
    "> Module differences are large (M01 30% vs M03 62%), and education and age also follow clear "
    "ordinal trends. Gender is almost flat."
))

cells.append(md(
    "## Imputed Placeholder Blocks\n\n"
    "When a student has no score, every score column holds the same value. When a student has no "
    "online activity, all 21 activity columns hold the column medians. This cell measures both "
    "patterns and checks the documented formulas, such as `interaction_volume = sum(week1..4)`."
))

cells.append(code(
    "weeks = ['week1_interactions', 'week2_interactions', 'week3_interactions', 'week4_interactions']\n"
    "no_score = both[both.has_score == 0]\n"
    "fill = {c: no_score[c].mode()[0] for c in ['avg_score', 'score_Assessment_1', 'score_Assessment_2',\n"
    "                                           'avg_submission_delay', 'weighted_score_total']}\n"
    "print('fill values when has_score=0:', fill)\n"
    "print('share equal to fill | has_score=0:', {c: round((no_score[c] == v).mean(), 4) for c, v in fill.items()})\n"
    "\n"
    "violates = ~np.isclose(both.interaction_volume, both[weeks].sum(1))\n"
    "print(f'\\nrows where volume != sum(weeks): {violates.sum()} ({violates.mean():.2%})')\n"
    "print('distinct activity vectors among them:', both.loc[violates, weeks + ['active_days']].drop_duplicates().shape[0])\n"
    "print('that vector:', both.loc[violates, weeks + ['interaction_volume', 'active_days']].iloc[0].to_dict())\n"
    "print('column medians:', both[weeks + ['interaction_volume', 'active_days']].median().to_dict())\n"
    "\n"
    "tr_viol = violates[:len(train)]\n"
    "print('\\nrisk | imputed activity block:', train.loc[tr_viol, TARGET].mean().round(4),\n"
    "      '| otherwise:', train.loc[~tr_viol, TARGET].mean().round(4))\n"
    "\n"
    "fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))\n"
    "for i, c in enumerate(['avg_score', 'score_Assessment_1', 'weighted_score_total']):\n"
    "    for h, col in [(0, 'C3'), (1, 'C0')]:\n"
    "        ax[i].hist(both.loc[both.has_score == h, c], bins=50, alpha=0.55, color=col, label=f'has_score={h}')\n"
    "    ax[i].set_title(f'{c}: placeholder spike'); ax[i].legend()\n"
    "plt.tight_layout(); plt.show()"
))

cells.append(md(
    "#### Insights\n\n"
    "> Every student without a score carries `avg_score=77`, `score_Assessment_1=70`, `delay=-1`, and "
    "`weighted_score_total=4.25`. These are medians, not real scores. The same fill appears per "
    "assessment whenever that assessment was not completed, which is why `submitted_Assessment_*` is "
    "a constant 1.\n\n"
    "> 14.3% of rows break every activity formula at once, and all of them share a single "
    "activity vector equal to the column medians. These are students with no recorded online "
    "activity (no real row has `interaction_volume=0`). Their risk is 95.2% against 45.6% for the "
    "rest, which makes this one of the strongest signals in the data.\n\n"
    "> The remaining rows satisfy every formula exactly. The documented day range (0-27) is wrong, "
    "since activity days reach 28, so the window has 29 days."
))

cells.append(md(
    "## Duplicates and Train-Test Shift\n\n"
    "Exact duplicates can leak labels across folds, and a distribution shift between train and test "
    "would make cross-validation optimistic. Adversarial validation answers the second question: if "
    "a model cannot tell train from test, CV estimates transfer to the leaderboard."
))

cells.append(code(
    "feat_raw = [c for c in train.columns if c not in ('id', TARGET)]\n"
    "dup = train.duplicated(feat_raw, keep=False)\n"
    "groups = train[dup].groupby(feat_raw)[TARGET].agg(['size', 'mean'])\n"
    "print(f'exact duplicate rows: {dup.sum()}, conflicting-label groups: {((groups[\"mean\"] > 0) & (groups[\"mean\"] < 1)).sum()}')\n"
    "\n"
    "def adversarial_auc(a, b):\n"
    "    X = pd.concat([a, b], ignore_index=True).drop(columns=['id', TARGET], errors='ignore')\n"
    "    for c in X.select_dtypes(exclude='number'):\n"
    "        X[c] = X[c].astype('category')\n"
    "    y = np.r_[np.zeros(len(a)), np.ones(len(b))]\n"
    "    clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, verbose=-1, random_state=0)\n"
    "    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method='predict_proba')[:, 1]\n"
    "    return roc_auc_score(y, p)\n"
    "\n"
    "label_fix = lambda d: d.assign(code_module=d.code_module.replace('GGG', 'M07'),\n"
    "                               highest_education=d.highest_education.replace('A level', 'A Level'))\n"
    "print(f'adversarial AUC raw: {adversarial_auc(train, test):.4f}')\n"
    "print(f'adversarial AUC after label fixes: {adversarial_auc(label_fix(train), label_fix(test)):.4f}')\n"
    "ks = pd.Series({c: ks_2samp(train[c], test[c]).statistic for c in num_cols}).sort_values(ascending=False)\n"
    "print('largest KS statistics:', ks.head(5).round(4).to_dict())"
))

cells.append(md(
    "#### Insights\n\n"
    "> Only 8 train rows are exact duplicates and none have conflicting labels, so deduplication has "
    "no effect. The visible duplication comes from the imputed no-activity block (14.4% of train), which "
    "is equally frequent in test (14.6%). It is a real population rather than a leak, so it is kept and "
    "flagged instead of removed. To keep it from inflating the score, the evaluation section also reports "
    "metrics on the subset with real activity.\n\n"
    "> The raw adversarial AUC of 0.87 comes entirely from `highest_education` and `code_module`. "
    "After the two label fixes it drops to 0.50, so the test set is drawn from the same distribution as "
    "train. Stratified K-fold CV is therefore a faithful proxy for both public and private leaderboard "
    "scores, and leaderboard probing is unnecessary."
))


# ---------------------------------------------------------------------------
# Section 4: Preprocessing
# ---------------------------------------------------------------------------
cells.append(section("Preprocessing", "4"))

cells.append(md(
    "Each EDA finding maps to one preprocessing rule. The `clean` function fixes labels, turns every "
    "imputed placeholder back into `NaN` with an explicit flag, and adds ordinal encodings. The "
    "`add_features` function adds engagement features that the raw columns only express indirectly."
))

cells.append(md(
    "## Cleaning\n\n"
    "Placeholders become `NaN` because gradient-boosted trees learn a dedicated direction for missing "
    "values. A fake score of 77 would otherwise sit among genuine scores of 77. The `no_activity` flag "
    "is detected from the broken formula (`volume != sum(weeks)`) rather than from hardcoded median "
    "values, so it remains valid even if the medians shift."
))

cells.append(code(
    "WEEKS = ['week1_interactions', 'week2_interactions', 'week3_interactions', 'week4_interactions']\n"
    "ACT = ['interaction_volume', 'active_days', 'unique_sites', 'unique_activity_types', 'avg_daily_interactions',\n"
    "       'max_daily_interactions', 'interaction_variability', 'first_activity_day', 'last_activity_day', *WEEKS,\n"
    "       'interaction_trend', 'early_interactions', 'late_interactions', 'late_to_early_interactions_ratio',\n"
    "       'avg_interactions_per_active_day', 'active_weeks', 'avg_interactions_per_active_week', 'activity_span_days']\n"
    "SCORE = ['avg_score', 'median_score', 'max_score', 'min_score', 'score_std', 'score_trend',\n"
    "         'avg_submission_delay', 'median_submission_delay', 'max_submission_delay', 'min_submission_delay',\n"
    "         'weighted_score_total', 'submitted_count', 'late_submission_count']\n"
    "A1 = ['score_Assessment_1', 'weighted_score_Assessment_1', 'submission_delay_Assessment_1']\n"
    "A2 = ['score_Assessment_2', 'weighted_score_Assessment_2', 'submission_delay_Assessment_2']\n"
    "DROP = ['submitted_Assessment_1', 'submitted_Assessment_2', 'median_score', 'median_submission_delay',\n"
    "        'avg_daily_interactions']\n"
    "IMD = {f'{10 * i}-{10 * (i + 1)}%': i for i in range(10)}\n"
    "EDU = {'lower than a level': 0, 'a level': 1, 'he qualification': 2, 'post graduate qualification': 3}\n"
    "AGE = {'0-35': 0, '35-55': 1, '55<=': 2}\n"
    "CATS = ['code_module', 'code_presentation', 'cohort', 'gender', 'region', 'highest_education', 'imd_band',\n"
    "        'age_band', 'disability']\n"
    "\n"
    "def clean(df):\n"
    "    d = df.copy()\n"
    "    d['code_module'] = d.code_module.replace('GGG', 'M07')\n"
    "    m05_as_m07 = (d.code_module == 'M05') & (d.code_presentation == 'P12') & (d.module_presentation_length == 261)\n"
    "    d.loc[m05_as_m07, 'code_module'] = 'M07'\n"
    "    d['highest_education'] = d.highest_education.str.strip().str.lower()\n"
    "    d['region'] = d.region.str.replace(' ', '').str.capitalize()\n"
    "    d['cohort'] = d.code_module + '_' + d.code_presentation\n"
    "\n"
    "    d['no_activity'] = (~np.isclose(d.interaction_volume, d[WEEKS].sum(1))).astype(int)\n"
    "    d.loc[d.no_activity == 1, ACT] = np.nan\n"
    "    d.loc[d.has_score == 0, SCORE] = np.nan\n"
    "    d.loc[d.assessment_completion_rate_Assessment_1 == 0, A1] = np.nan\n"
    "    d.loc[d.assessment_completion_rate_Assessment_2 == 0, A2] = np.nan\n"
    "\n"
    "    d['imd_num'] = d.imd_band.map(IMD)\n"
    "    d['edu_num'] = d.highest_education.map(EDU)\n"
    "    d['age_num'] = d.age_band.map(AGE)\n"
    "    return d.drop(columns=DROP)"
))

cells.append(md(
    "## Feature Engineering\n\n"
    "The added features target dropout behaviour directly: recency of the last activity, the share "
    "of activity in week 4, the largest week-to-week drop, workload-normalised activity, and the "
    "number of missed assessments. Course designs differ, so 200 interactions mean something different "
    "in each cohort. Percentile ranks within `module x presentation` remove that difference. The ranks use "
    "train and test features together without labels, so no target information leaks."
))

cells.append(code(
    "def add_features(d):\n"
    "    d = d.copy()\n"
    "    w = d[WEEKS]\n"
    "    d['days_since_last_activity'] = 28 - d.last_activity_day\n"
    "    d['week4_share'] = d.week4_interactions / d.interaction_volume\n"
    "    d['week4_zero'] = (d.week4_interactions == 0).astype(float).where(d.no_activity == 0)\n"
    "    d['active_day_ratio'] = d.active_days / (29 - d.first_activity_day)\n"
    "    d['sites_per_day'] = d.unique_sites / d.active_days\n"
    "    d['inter_per_credit'] = d.interaction_volume / d.studied_credits\n"
    "    d['late_registration'] = (d.registration_days_from_start > 0).astype(int)\n"
    "    d['reg_abs_log'] = np.sign(d.registration_days_from_start) * np.log1p(d.registration_days_from_start.abs())\n"
    "    d['max_week_drop'] = (w.shift(-1, axis=1) - w).iloc[:, :3].min(1)\n"
    "    d['missed_due'] = d.assessments_due_total * (1 - d.assessment_completion_rate)\n"
    "    d['score_x_completion'] = d.avg_score.fillna(0) * d.assessment_completion_rate\n"
    "    for c in ['interaction_volume', 'active_days', 'unique_sites', 'last_activity_day', 'week4_interactions',\n"
    "              'avg_score', 'registration_days_from_start']:\n"
    "        d[f'{c}_cohort_pct'] = d.groupby('cohort')[c].rank(pct=True)\n"
    "    return d\n"
    "\n"
    "def prepare(train_df, test_df):\n"
    "    n = len(train_df)\n"
    "    full = add_features(clean(pd.concat([train_df, test_df], ignore_index=True)))\n"
    "    for c in CATS:\n"
    "        full[c] = full[c].astype('category')\n"
    "    return full.iloc[:n].reset_index(drop=True), full.iloc[n:].reset_index(drop=True)\n"
    "\n"
    "ctr, cte = prepare(train, test)\n"
    "X = ctr.drop(columns=['id', TARGET])\n"
    "y = ctr[TARGET].values\n"
    "X_test = cte[X.columns]\n"
    "print(f'features: {X.shape[1]}  train: {X.shape}  test: {X_test.shape}')"
))

# ---------------------------------------------------------------------------
# Section 5: Preprocessing verification
# ---------------------------------------------------------------------------
cells.append(section("Preprocessing Verification", "5"))

cells.append(md(
    "Preprocessing that is right in theory can still be broken in practice, for example through a "
    "division by zero or a category that silently disappears. Every promise of the cleaning step is "
    "therefore asserted, and the cleaned features are plotted per class to confirm they look as expected."
))

cells.append(md(
    "## Assertions\n\n"
    "Each check below corresponds to one EDA finding. During development, the first version of "
    "`active_day_ratio` divided by `28 - first_activity_day` and produced `inf` for students whose only "
    "activity was on day 28. The infinity check caught it, and the denominator now uses the true "
    "29-day window."
))

cells.append(code(
    "checks = {\n"
    "    'no inf in numeric features': not np.isinf(X.select_dtypes('number')).any().any(),\n"
    "    'train/test category sets identical': all(set(ctr[c].dropna()) == set(cte[c].dropna())\n"
    "                                              for c in ['code_module', 'highest_education', 'region', 'imd_band']),\n"
    "    'GGG removed': 'GGG' not in set(cte.code_module.astype(str)),\n"
    "    'row order preserved': (ctr.id.values == train.id.values).all() and (cte.id.values == test.id.values).all(),\n"
    "    'activity NaN iff no_activity': (ctr.interaction_volume.isna() == ctr.no_activity.eq(1)).all(),\n"
    "    'score NaN iff has_score=0': (ctr.avg_score.isna() == ctr.has_score.eq(0)).all(),\n"
    "    'A1 NaN iff A1 not completed': (ctr.score_Assessment_1.isna() == ctr.assessment_completion_rate_Assessment_1.eq(0)).all(),\n"
    "    'volume == sum(weeks) on active rows': np.allclose(ctr.loc[ctr.no_activity == 0, 'interaction_volume'],\n"
    "                                                        ctr.loc[ctr.no_activity == 0, WEEKS].sum(1)),\n"
    "    'activity days within 0..28': ctr.last_activity_day.max() == 28,\n"
    "}\n"
    "for k, v in checks.items():\n"
    "    print(f\"[{'OK' if v else 'FAIL'}] {k}\")\n"
    "assert all(checks.values())\n"
    "print('no_activity share train/test:', ctr.no_activity.mean().round(4), cte.no_activity.mean().round(4))\n"
    "print('genuine scores of 77 kept:', int((ctr.avg_score == 77).sum()))"
))

cells.append(md(
    "## Cleaned Features per Class\n\n"
    "The plots show what the model now sees for each class, with the missing share in the legend. "
    "The univariate AUC table compares raw and cleaned versions of the same columns."
))

cells.append(code(
    "show = ['interaction_volume', 'days_since_last_activity', 'avg_score', 'score_Assessment_2',\n"
    "        'registration_days_from_start', 'active_days', 'week4_interactions', 'interaction_volume_cohort_pct']\n"
    "logged = {'interaction_volume', 'week4_interactions'}\n"
    "fig, axes = plt.subplots(2, 4, figsize=(18, 7))\n"
    "for c, ax in zip(show, axes.ravel()):\n"
    "    for cls, col in [(0, 'C0'), (1, 'C3')]:\n"
    "        s = ctr.loc[ctr[TARGET] == cls, c]\n"
    "        v = np.log1p(s.dropna()) if c in logged else s.dropna()\n"
    "        ax.hist(v, bins=50, alpha=0.5, density=True, color=col, label=f'y={cls} (NaN {s.isna().mean():.0%})')\n"
    "    ax.set_title(c + (' [log1p]' if c in logged else '')); ax.legend(fontsize=7)\n"
    "plt.tight_layout(); plt.show()\n"
    "\n"
    "def univariate_auc(s, target):\n"
    "    s = s.astype(float)\n"
    "    s = s.fillna(s.min() - 1)\n"
    "    a = roc_auc_score(target, s)\n"
    "    return max(a, 1 - a)\n"
    "\n"
    "cmp_cols = ['active_days', 'interaction_volume', 'unique_sites', 'avg_score', 'max_score', 'score_Assessment_2']\n"
    "print(pd.DataFrame({'raw': [univariate_auc(train[c], y) for c in cmp_cols],\n"
    "                    'cleaned': [univariate_auc(ctr[c], y) for c in cmp_cols]}, index=cmp_cols).round(4))"
))

cells.append(md(
    "#### Insights\n\n"
    "> All assertions pass, and the cleaned distributions behave as the EDA predicted. At-risk students "
    "have lower and later-fading engagement, lower scores, and far more missing activity (26% vs 1%). "
    "Removing the placeholders raises the univariate AUC of `active_days` from 0.65 to 0.75 and of "
    "`avg_score` from 0.62 to 0.71.\n\n"
    "> A CV ablation run during development (raw vs flag-only vs cleaned vs cleaned plus features) showed all "
    "variants within 0.001 AUC for LightGBM, because trees can already isolate the exact placeholder values. "
    "The cleaning is kept anyway. It makes the label fixes explicit and keeps the features honest for the "
    "linear baseline. It also protects against a shift in placeholder values, at no measurable cost."
))

# ---------------------------------------------------------------------------
# Section 6: Model selection
# ---------------------------------------------------------------------------
cells.append(section("Model Selection", "6"))

cells.append(md(
    "Four model families are compared on identical folds: a regularised logistic regression as a sanity "
    "baseline, and LightGBM, XGBoost, and CatBoost. Each GBDT uses hyperparameters tuned locally with "
    "Optuna (40 trials for LightGBM and XGBoost, 20 for CatBoost). The tuning objective was out-of-fold ROC-AUC "
    "rather than F1, because AUC is smooth and threshold-free while F1 is too noisy to optimise without "
    "overfitting the folds."
))

cells.append(md(
    "## Cross-Validation Helpers\n\n"
    "Folds are stratified on `cohort x target` and repeated over three seeds. Every model trains with "
    "early stopping on its validation fold, and the test predictions are averaged over all 15 fold models. "
    "XGBoost and CatBoost use the GPUs when available."
))

cells.append(code(
    "N_GPU = len(os.popen('nvidia-smi -L 2>/dev/null').read().strip().splitlines()) if CFG.USE_GPU else 0\n"
    "strat = ctr.cohort.astype(str) + '_' + ctr[TARGET].astype(str)\n"
    "cat_in_X = [c for c in CATS if c in X]\n"
    "\n"
    "def make_folds(seed):\n"
    "    return list(StratifiedKFold(CFG.N_FOLDS, shuffle=True, random_state=seed).split(X, strat))\n"
    "\n"
    "def to_str_cats(df):\n"
    "    return df.assign(**{c: df[c].astype(str) for c in cat_in_X})\n"
    "\n"
    "def fit_predict(kind, Xtr, ytr, Xva, yva, Xte, seed):\n"
    "    if kind == 'lgb':\n"
    "        m = lgb.LGBMClassifier(**CFG.LGB, random_state=seed, verbose=-1, n_jobs=os.cpu_count())\n"
    "        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(200, verbose=False)])\n"
    "        return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1], m.best_iteration_\n"
    "    if kind == 'xgb':\n"
    "        m = xgb.XGBClassifier(**CFG.XGB, random_state=seed, enable_categorical=True, tree_method='hist',\n"
    "                              device='cuda' if N_GPU else 'cpu', early_stopping_rounds=200,\n"
    "                              eval_metric='logloss', n_jobs=os.cpu_count())\n"
    "        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)\n"
    "        return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1], m.best_iteration\n"
    "    gpu = dict(task_type='GPU', devices='0:1' if N_GPU > 1 else '0') if N_GPU else dict(thread_count=os.cpu_count())\n"
    "    m = CatBoostClassifier(**CFG.CAT, **gpu, random_seed=seed, cat_features=cat_in_X, verbose=0, allow_writing_files=False,\n"
    "                           early_stopping_rounds=200, eval_metric='Logloss')\n"
    "    m.fit(to_str_cats(Xtr), ytr, eval_set=(to_str_cats(Xva), yva))\n"
    "    return m.predict_proba(to_str_cats(Xva))[:, 1], m.predict_proba(to_str_cats(Xte))[:, 1], m.get_best_iteration()\n"
    "\n"
    "def run_cv(kind):\n"
    "    oof_seeds, test_preds, iters, fold_ids = [], [], [], np.zeros(len(y), int)\n"
    "    for seed in CFG.SEEDS:\n"
    "        oof = np.zeros(len(y))\n"
    "        for k, (trn, val) in enumerate(make_folds(seed)):\n"
    "            pv, pt, it = fit_predict(kind, X.iloc[trn], y[trn], X.iloc[val], y[val], X_test, seed)\n"
    "            oof[val] = pv\n"
    "            test_preds.append(pt)\n"
    "            iters.append(it)\n"
    "            if seed == CFG.SEEDS[0]:\n"
    "                fold_ids[val] = k\n"
    "        oof_seeds.append(oof)\n"
    "    return dict(oof=np.mean(oof_seeds, 0), oof_seeds=oof_seeds, test=np.mean(test_preds, 0),\n"
    "                iters=iters, fold_ids=fold_ids)\n"
    "\n"
    "def best_f1(target, prob, lo=0.2, hi=0.8):\n"
    "    ts = np.linspace(lo, hi, 241)\n"
    "    f = np.array([f1_score(target, prob > t) for t in ts])\n"
    "    return f.max(), ts[f.argmax()]\n"
    "\n"
    "print('GPUs detected:', N_GPU)"
))

cells.append(md(
    "## Logistic Regression Baseline\n\n"
    "A linear model on median-imputed, standardised numerics plus one-hot categoricals shows how much "
    "of the signal is simple and monotone. If the GBDTs barely beat it, the ceiling is set by the data rather "
    "than the model."
))

cells.append(code(
    "num_in_X = [c for c in X if c not in CATS]\n"
    "logreg = make_pipeline(\n"
    "    ColumnTransformer([\n"
    "        ('num', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), num_in_X),\n"
    "        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_in_X)]),\n"
    "    LogisticRegression(C=0.3, max_iter=3000))\n"
    "\n"
    "results = {}\n"
    "oof_seeds, test_preds = [], []\n"
    "for seed in CFG.SEEDS:\n"
    "    oof = np.zeros(len(y))\n"
    "    for trn, val in make_folds(seed):\n"
    "        logreg.fit(X.iloc[trn], y[trn])\n"
    "        oof[val] = logreg.predict_proba(X.iloc[val])[:, 1]\n"
    "        test_preds.append(logreg.predict_proba(X_test)[:, 1])\n"
    "    oof_seeds.append(oof)\n"
    "results['logreg'] = dict(oof=np.mean(oof_seeds, 0), oof_seeds=oof_seeds, test=np.mean(test_preds, 0))\n"
    "print(f\"logreg OOF AUC {roc_auc_score(y, results['logreg']['oof']):.4f}  F1 {best_f1(y, results['logreg']['oof'])[0]:.4f}\")"
))

cells.append(md(
    "## Gradient-Boosted Trees\n\n"
    "The three GBDTs are trained with the tuned parameters from `Settings`. The median best iteration is "
    "printed to confirm that early stopping, rather than the iteration cap, decides model size."
))

cells.append(code(
    "for kind in ['lgb', 'xgb', 'cat']:\n"
    "    results[kind] = run_cv(kind)\n"
    "    r = results[kind]\n"
    "    print(f\"{kind}: OOF AUC {roc_auc_score(y, r['oof']):.4f}  F1 {best_f1(y, r['oof'])[0]:.4f}  \"\n"
    "          f\"median best iter {np.median(r['iters']):.0f}\")"
))

cells.append(md(
    "## Comparison and Blend\n\n"
    "The models are compared on OOF AUC, F1 at 0.5, and F1 at the best threshold. AUC is also reported "
    "on the hard subset of students with real activity, where the imputed no-activity block cannot "
    "inflate the score. The blend averages the three GBDT probabilities with equal weights. Stacking "
    "with a logistic meta-model was tested locally and gave no gain over the plain mean."
))

cells.append(code(
    "results['blend'] = dict(oof=np.mean([results[k]['oof'] for k in ['lgb', 'xgb', 'cat']], 0),\n"
    "                        test=np.mean([results[k]['test'] for k in ['lgb', 'xgb', 'cat']], 0))\n"
    "hard = (ctr.no_activity == 0).values\n"
    "rows = []\n"
    "for k, r in results.items():\n"
    "    f, t = best_f1(y, r['oof'])\n"
    "    rows.append(dict(model=k, auc=roc_auc_score(y, r['oof']), f1_at_05=f1_score(y, r['oof'] > 0.5),\n"
    "                     f1_best=f, threshold=t, auc_hard=roc_auc_score(y[hard], r['oof'][hard]),\n"
    "                     f1_seed_std=np.std([best_f1(y, q)[0] for q in r.get('oof_seeds', [r['oof']])])))\n"
    "comparison = pd.DataFrame(rows).set_index('model')\n"
    "print(comparison.round(4))\n"
    "print('\\nOOF correlation:')\n"
    "print(pd.DataFrame({k: results[k]['oof'] for k in ['logreg', 'lgb', 'xgb', 'cat']}).corr().round(4))\n"
    "\n"
    "fig, ax = plt.subplots(figsize=(8, 3))\n"
    "comparison.f1_best.plot.barh(ax=ax, xlim=(comparison.f1_best.min() - 0.01, comparison.f1_best.max() + 0.005))\n"
    "ax.set_title('OOF F1 at best threshold'); plt.tight_layout(); plt.show()"
))

cells.append(md(
    "#### Insights\n\n"
    "> The three GBDTs land within about 0.001 AUC of each other (about 0.847), and their OOF predictions "
    "correlate above 0.99. The logistic baseline reaches 0.841, so most of the signal is simple and monotone, "
    "and the remaining gap is the non-linear interaction between engagement and assessment features.\n\n"
    "> The equal-weight blend is the most stable choice. It adds a small AUC gain, and averaging 45 models "
    "(3 families x 15 folds) lowers the variance of the test predictions, which matters more than a gain "
    "of 0.0005 that would not survive the leaderboard noise."
))

# ---------------------------------------------------------------------------
# Section 7: Evaluation
# ---------------------------------------------------------------------------
cells.append(section("Evaluation", "7"))

cells.append(md(
    "The evaluation selects the decision threshold, checks that the threshold is stable across folds, "
    "breaks the errors down by segment, and simulates the public/private leaderboard split. The goal is "
    "a submission whose public and private F1 stay close."
))

cells.append(md(
    "## Threshold Selection and Stability\n\n"
    "F1 is maximised below 0.5 when the positive class is the majority, because a missed positive costs "
    "more F1 than a false alarm. The threshold is chosen on the pooled OOF predictions. The per-fold "
    "optimum shows whether that choice is stable or a lucky spike."
))

cells.append(code(
    "p_oof, p_test = results['blend']['oof'], results['blend']['test']\n"
    "f1_oof, THR = best_f1(y, p_oof)\n"
    "fold_ids = results['lgb']['fold_ids']\n"
    "per_fold = pd.DataFrame([dict(fold=k, thr=best_f1(y[fold_ids == k], p_oof[fold_ids == k])[1],\n"
    "                              f1_at_global=f1_score(y[fold_ids == k], p_oof[fold_ids == k] > THR),\n"
    "                              f1_at_05=f1_score(y[fold_ids == k], p_oof[fold_ids == k] > 0.5))\n"
    "                         for k in range(CFG.N_FOLDS)])\n"
    "print(per_fold.round(4))\n"
    "print(f'\\nglobal threshold {THR:.3f}  OOF F1 {f1_oof:.4f}  per-fold F1 {per_fold.f1_at_global.mean():.4f} '\n"
    "      f'+/- {per_fold.f1_at_global.std():.4f}  per-fold thr std {per_fold.thr.std():.3f}')\n"
    "\n"
    "ts = np.linspace(0.2, 0.8, 121)\n"
    "fig, ax = plt.subplots(1, 2, figsize=(13, 4))\n"
    "ax[0].plot(ts, [f1_score(y, p_oof > t) for t in ts], label='F1')\n"
    "ax[0].plot(ts, [precision_score(y, p_oof > t) for t in ts], label='precision', alpha=0.7)\n"
    "ax[0].plot(ts, [recall_score(y, p_oof > t) for t in ts], label='recall', alpha=0.7)\n"
    "ax[0].axvline(THR, c='k', ls='--'); ax[0].set_xlabel('threshold'); ax[0].legend(); ax[0].set_title('OOF metrics vs threshold')\n"
    "for cls, col in [(0, 'C0'), (1, 'C3')]:\n"
    "    ax[1].hist(p_oof[y == cls], bins=60, alpha=0.55, color=col, label=f'y={cls}')\n"
    "ax[1].axvline(THR, c='k', ls='--'); ax[1].legend(); ax[1].set_title('OOF probability by class')\n"
    "plt.tight_layout(); plt.show()"
))

cells.append(md(
    "## Confusion Matrix and Segment Breakdown\n\n"
    "The confusion matrix at the chosen threshold shows the precision/recall trade-off, and the segment "
    "table shows where the errors concentrate."
))

cells.append(code(
    "pred = (p_oof > THR).astype(int)\n"
    "cm = confusion_matrix(y, pred)\n"
    "print(f'precision {precision_score(y, pred):.4f}  recall {recall_score(y, pred):.4f}  F1 {f1_score(y, pred):.4f}')\n"
    "\n"
    "seg = pd.DataFrame({'y': y, 'p': p_oof, 'pred': pred, 'cohort': ctr.cohort.astype(str),\n"
    "                    'no_activity': ctr.no_activity, 'has_score': ctr.has_score,\n"
    "                    'no_submission': ctr.no_submission_by_cutoff})\n"
    "def seg_stats(g):\n"
    "    return pd.Series(dict(n=len(g), risk=g.y.mean(), f1=f1_score(g.y, g.pred, zero_division=0),\n"
    "                          auc=roc_auc_score(g.y, g.p) if g.y.nunique() > 1 else np.nan))\n"
    "for k in ['no_activity', 'has_score', 'no_submission']:\n"
    "    print(f'\\n[{k}]'); print(seg.groupby(k).apply(seg_stats).round(3))\n"
    "by_cohort = seg.groupby('cohort').apply(seg_stats)\n"
    "\n"
    "fig, ax = plt.subplots(1, 2, figsize=(13, 4))\n"
    "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax[0], xticklabels=['pred 0', 'pred 1'], yticklabels=['true 0', 'true 1'])\n"
    "ax[0].set_title(f'Confusion matrix @ {THR:.3f}')\n"
    "ax[1].scatter(by_cohort.risk, by_cohort.auc, s=by_cohort.n / 10)\n"
    "for c, r in by_cohort.iterrows():\n"
    "    ax[1].annotate(c, (r.risk, r.auc), fontsize=7)\n"
    "ax[1].set_xlabel('cohort risk rate'); ax[1].set_ylabel('cohort AUC'); ax[1].set_title('AUC per cohort')\n"
    "plt.tight_layout(); plt.show()"
))

cells.append(md(
    "#### Insights\n\n"
    "> Students with no activity or a missed submission are almost always at risk and are predicted with "
    "F1 above 0.97. The difficulty lies with active students who have not missed anything yet: their "
    "AUC is about 0.77, and they make up most of the probabilities between 0.35 and 0.65.\n\n"
    "> M07 is the weakest module (AUC about 0.70) because none of its students has a graded assessment by "
    "week 4, so the model relies on activity and demographics alone. M01 is small and low-risk, which "
    "lowers its F1 even though its AUC is reasonable."
))

cells.append(md(
    "## Public / Private Leaderboard Simulation\n\n"
    "The test set has 6,502 rows, split 30/70 into public and private. Repeatedly drawing test-sized "
    "samples from the OOF predictions and splitting them the same way shows how far the two leaderboards "
    "can drift from sampling noise alone."
))

cells.append(code(
    "rng = np.random.default_rng(CFG.SEED)\n"
    "n_test, pubs, privs = len(X_test), [], []\n"
    "for _ in range(2000):\n"
    "    idx = rng.choice(len(y), n_test, replace=False)\n"
    "    cut = int(0.3 * n_test)\n"
    "    a, b = idx[:cut], idx[cut:]\n"
    "    pubs.append(f1_score(y[a], p_oof[a] > THR))\n"
    "    privs.append(f1_score(y[b], p_oof[b] > THR))\n"
    "pubs, privs = np.array(pubs), np.array(privs)\n"
    "gap = np.abs(pubs - privs)\n"
    "print(f'public  F1 {pubs.mean():.4f} +/- {pubs.std():.4f}')\n"
    "print(f'private F1 {privs.mean():.4f} +/- {privs.std():.4f}')\n"
    "print(f'|public - private| median {np.median(gap):.4f}, 95th percentile {np.quantile(gap, 0.95):.4f}')\n"
    "\n"
    "print(f'\\npredicted positive rate  OOF {(p_oof > THR).mean():.4f}  test {(p_test > THR).mean():.4f}')\n"
    "print(f'mean probability         OOF {p_oof.mean():.4f}  test {p_test.mean():.4f}')\n"
    "\n"
    "fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))\n"
    "ax[0].hist(pubs, bins=50, alpha=0.6, label='public 30%'); ax[0].hist(privs, bins=50, alpha=0.6, label='private 70%')\n"
    "ax[0].legend(); ax[0].set_title('Simulated leaderboard F1')\n"
    "ax[1].hist(p_oof, bins=60, alpha=0.5, density=True, label='OOF'); ax[1].hist(p_test, bins=60, alpha=0.5, density=True, label='test')\n"
    "ax[1].axvline(THR, c='k', ls='--'); ax[1].legend(); ax[1].set_title('OOF vs test probability distribution')\n"
    "plt.tight_layout(); plt.show()"
))

cells.append(md(
    "#### Insights\n\n"
    "> The simulated public F1 has a standard deviation of about 0.01, and the public/private gap is about "
    "0.008 at the median and about 0.024 at the 95th percentile. A public leaderboard difference smaller than "
    "about 0.02 is therefore noise, which is why submissions are selected on CV and never tuned against the "
    "public score.\n\n"
    "> The test probability distribution and predicted positive rate match the OOF ones, which confirms "
    "that the threshold chosen on OOF transfers to the test set."
))

# ---------------------------------------------------------------------------
# Section 8: Submission
# ---------------------------------------------------------------------------
cells.append(section("Submission", "8"))

cells.append(md(
    "The submission applies the OOF-selected threshold to the blended test probabilities and follows the "
    "`id,at_risk` format of `sample_submission.csv`. The format and id order are asserted before writing."
))

cells.append(code(
    "submission = pd.DataFrame({'id': test.id.values, TARGET: (p_test > THR).astype(int)})\n"
    "submission = sub[['id']].merge(submission, on='id', how='left')\n"
    "assert submission[TARGET].notna().all() and len(submission) == len(sub)\n"
    "assert list(submission.columns) == list(sub.columns)\n"
    "submission.to_csv(CFG.OUTPUT_DIR / 'submission.csv', index=False)\n"
    "pd.DataFrame({'id': test.id.values, 'prob': p_test}).to_csv(CFG.OUTPUT_DIR / 'test_probabilities.csv', index=False)\n"
    "print(submission.head())\n"
    "print(submission[TARGET].value_counts(normalize=True).round(4))\n"
    "print('saved ->', CFG.OUTPUT_DIR / 'submission.csv')"
))

# ---------------------------------------------------------------------------
# Notebook writer
# ---------------------------------------------------------------------------
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
        "accelerator": "GPU",
    },
    "cells": cells,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {len(cells)} cells -> {OUT}")
