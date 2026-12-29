"""Tabele, slike in številke za poglavje Rezultati.

Viri (repozitorij s kodo, results/runs/; kaj je kateri zagon: CLAUDE.md, Run registry):
  cc18_boost_lr005/combined    rezultat diplome na OpenML-CC18 (glavni protokol): XGBoost in
                               LightGBM s stopnjo učenja 0,05 in 200 drevesi iz
                               cc18_boost_lr005, naključni gozd iz cc18_v4, CatBoost,
                               TabPFN-3.5 in TabICL iz cc18_v3
  medic3_raw_boost_lr005/combined,   Medic3 z vsemi 220 razredi oziroma s 160
  medic3_160_boost_lr005/combined    najpogostejšimi, sestavljeno enako
  cc18_v4/combined, medic3_raw_v2/combined, medic3_160_v2/combined
                               iste primerjave s privzetim XGBoostom in LightGBM (tabela
                               tab_nastavitve)
  cc18_v3 / cc18_v2            primerjava TabPFN-3 in TabPFN-3.5 (samo številke v besedilu;
                               cc18_v2 iz gita, commit V2_COMMIT)
  cc18_xgb_tuned               poskus uglaševanja
  cc18_leakage, cc18_leakage_ext, medic3_160_leakage    test uhajanja podatkov

Zagon (iz korena repozitorija s kodo, v okolju tabular3.5):
    cd ../Diplomsko-delo_Koda
    python ../Diplomsko-delo_Tabelaricni-temeljni-modeli/rezultati/generiraj_rezultate.py \
        ../Diplomsko-delo_Tabelaricni-temeljni-modeli/rezultati \
        ../Diplomsko-delo_Tabelaricni-temeljni-modeli/slike
Na koncu izpiše številke, ki so povzete v besedilu poglavja.
"""
import io, json, os, re, shutil, subprocess, sys
# Stalen datum v metapodatkih PDF (matplotlib ga bere iz SOURCE_DATE_EPOCH; 2026-10-28),
# da ponoven zagon ne spremeni slik, ki se po vsebini niso spremenile.
os.environ.setdefault('SOURCE_DATE_EPOCH', '1793145600')
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from src.stats import cd_diagram

RUNS = 'results/runs'
R = RUNS + '/cc18_boost_lr005/combined'; S = R + '/summary'
BOOST = RUNS + '/cc18_boost_lr005'; R_DEF = RUNS + '/cc18_v4/combined'
V3 = RUNS + '/cc18_v3'; V4 = RUNS + '/cc18_v4'
V2 = 'results/runs/cc18_v2'; V2_COMMIT = '5a14045'
M_RAW = RUNS + '/medic3_raw_boost_lr005/combined'; M_160 = RUNS + '/medic3_160_boost_lr005/combined'
OUT = sys.argv[1]; SLIKE = sys.argv[2]
IME = {'random_forest': 'Naključni gozd', 'xgboost': 'XGBoost', 'lightgbm': 'LightGBM',
       'catboost': 'CatBoost', 'tabpfn': 'TabPFN-3.5', 'tabicl': 'TabICL'}
TREES = ['catboost', 'lightgbm', 'xgboost', 'random_forest']

sources = json.load(open(R + '/sources.json'))
assert sources['new']['take'] == {'xgboost_lr005_n200': 'xgboost', 'lightgbm_lr005_n200': 'lightgbm'}
C_NEW, C_RF, C_BASE = (sources['new']['git_commit'], sources['base']['git_commit']['new']['git_commit'],
                       sources['base']['git_commit']['base']['git_commit'])
ov = pd.read_csv(S + '/overall.csv'); ovn = pd.read_csv(S + '/overall_nonsaturated.csv')
ORDER = list(ov.algorithm)  # po povprečnem rangu
pv = pd.read_csv(S + '/pivot.csv').set_index('dataset')
df = pd.read_csv(R + '/results.csv')
N = len(pv); N_SAT = int(pv.saturated.sum()); N_NS = N - N_SAT
N_OK = int(pv[ORDER].notna().all(axis=1).sum())
N_OK_NS = int(pv.loc[~pv.saturated, ORDER].notna().all(axis=1).sum())
N_FITS = int(df.groupby('algorithm').size().iloc[0])


def v2(path):
    return pd.read_csv(io.StringIO(subprocess.check_output(['git', 'show', f'{V2_COMMIT}:{V2}/{path}'], text=True)))
def n(x, d=4): return f"\\num{{{x:.{d}f}}}"
def e(p):  # p-vrednost: brez eksponentov, da je takoj vidno, kaj je pod mejo (mentor, 2026-12)
    return "$<$\\,\\num{0.001}" if p < 1e-3 else f"\\num{{{p:.3f}}}" if p >= 0.0995 else f"\\num{{{p:.4f}}}"
def ime(x):  # ime podatkovne množice: povsod ležeče, z mesti za prelom
    x = re.sub(r'(?<=[a-z])(?=[A-Z])', r'\\allowbreak ', x).replace('_', r'\_\allowbreak ')
    return r'\textit{' + x + '}'
def ns(x, d=4):  # razlika z izrecnim predznakom
    return f"\\num[retain-explicit-plus]{{{x:+.{d}f}}}"
def src(files, what=None):
    what = what or (f"cc18_boost_lr005/combined: XGBoost in LightGBM (0,05/200) iz cc18_boost_lr005, commit "
                    f"{C_NEW}, naključni gozd iz cc18_v4, commit {C_RF}, ostali iz cc18_v3, commit {C_BASE}")
    return "% Samodejno iz Diplomsko-delo_Koda/" + ", ".join(files) + f" ({what}). Ne urejaj na roko.\n"
M_WHAT = ("XGBoost in LightGBM (0,05/200) iz medic3_raw_boost_lr005/medic3_160_boost_lr005, naključni gozd iz "
          "medic3_raw_v2/medic3_160_v2, ostali iz medic3_raw/medic3_160")
def _raw(c):  # približna širina izpisane celice (za iskanje najširše v stolpcu)
    c = re.sub(r'\\rlap\{\$\^\{\*\}\$\}|\\textbf|\\bfseries|\\num(\[[^]]*\])?', '', c)
    c = c.replace('$\\pm$', '++').replace('$<$', '+').replace('\\,', '').replace('$^{*}$', '*')
    c = re.sub(r'(?<![\d.])(\d{2,})(\d{3})(?!\d)', r'\1 \2', re.sub(r'[{}$]', '', c)).strip()
    return sum(1.55 if x in '+-' else 0.55 if x in '.,:' else 0.35 if x == ' ' else 1 for x in c)
def centriraj(t):
    """Številske stolpce (r, pri p-vrednostih l) postavi na sredino pod glavo (mentor, 2026-12).

    Vrednosti ostanejo poravnane med seboj: krajša celica dobi nevidno širino najširše v
    stolpcu in stoji ob njenem desnem (p-vrednosti ob levem) robu. Besedilni stolpci in
    vrstice z \multicolumn ostanejo, kot so."""
    lines = t.split('\n')
    k = next(i for i, l in enumerate(lines) if l.startswith(('\\begin{tabular}{', '\\begin{longtable}{')))
    env, spec = re.match(r'(\\begin\{\w+\})\{(.*)\}$', lines[k]).groups()
    cols = re.findall(r'>\{[^}]*\}p\{[^}]*\}|[lrc]', spec)
    assert ''.join(cols) == spec, spec
    end = next(i for i in range(k, len(lines)) if lines[i].startswith('\\end{' + env[7:-1]))
    rows = {i: lines[i][:-3].split(' & ') for i in range(k + 1, end)
            if lines[i].endswith(' \\\\') and lines[i][:-3].count(' & ') == len(cols) - 1 and 'multicolumn' not in lines[i]}
    data = [i for i in rows if any('\\num' in c or re.fullmatch(r'[\d:/]+', c) for c in rows[i][1:])]
    head = [i for i in rows if i not in data]
    for j, c in enumerate(cols):
        if not (c == 'r' or (c == 'l' and any('p_' in rows[i][j] for i in head))):
            continue
        for i in data:
            if c == 'r': rows[i][j] = rows[i][j].replace('$^{*}$', '\\rlap{$^{*}$}')
        w = {i: _raw(rows[i][j]) for i in data if rows[i][j] not in ('--', '')}
        big = max(w, key=w.get)
        for i in w:
            if abs(w[i] - w[big]) > 0.01:
                fill = '\\hphantom{' + rows[big][j].replace('\\rlap{$^{*}$}', '') + '}'
                rows[i][j] = fill + '\\llap{' + rows[i][j] + '}' if c == 'r' else '\\rlap{' + rows[i][j] + '}' + fill
        cols[j] = 'c'
    for i, r in rows.items(): lines[i] = ' & '.join(r) + ' \\\\'
    lines[k] = env + '{' + ''.join(cols) + '}'
    rest = '\n'.join(lines[end + 1:])
    return '\n'.join(lines[:end + 1]) + '\n' + (centriraj(rest) if 'begin{tabular}' in rest else rest)
def write(name, text):
    if name != 'tab_domene.tex': text = centriraj(text)  # tab_domene ima le besedilo
    open(os.path.join(OUT, name), 'w').write(text)


# 1. Skupna primerjava ---------------------------------------------------------
m = ovn.set_index('algorithm')
assert N_OK == N and N_OK_NS == N_NS and int(ov.n_failed_datasets.sum()) == 0
# Vse tabele poglavja Rezultati imajo [H] (paket float): vsaka stoji natanko za
# odstavkom, ki jo opisuje, in ga ne preseka na prelomu strani (uporabnik, 2026-11-09).
def spread(col):  # mediana in medčetrtinski razmik povprečnega ROC-AUC čez množice
    return col.median(), col.quantile(0.75) - col.quantile(0.25)
t = src([S + '/overall.csv', S + '/overall_nonsaturated.csv', S + '/pivot.csv'])
t += r"""\begin{table}[H]
\centering
\caption{Skupna primerjava algoritmov na zbirki OpenML-CC18: povprečje, mediana in medčetrtinski razmik (IQR) ROC-AUC čez podatkovne množice, povprečni rang in število zmag (prvih mest, vključno z izenačitvami).}
\label{tab:skupno}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrrrrrr}
\hline
 & \multicolumn{5}{c}{vseh """ + str(N) + r""" množic} & \multicolumn{5}{c}{""" + str(N_NS) + r""" nenasičenih množic} \\
Algoritem & povpr. & mediana & IQR & rang & zmage & povpr. & mediana & IQR & rang & zmage \\
\hline
"""
for _, r in ov.iterrows():
    q = m.loc[r.algorithm]
    a_, b_ = spread(pv[r.algorithm]); c_, d_ = spread(pv.loc[~pv.saturated, r.algorithm])
    t += (f"{IME[r.algorithm]} & {n(r.mean_roc_auc_complete)} & {n(a_)} & {n(b_)} & {n(r.mean_rank,2)} & {int(r.n_wins)} & "
          f"{n(q.mean_roc_auc_complete)} & {n(c_)} & {n(d_)} & {n(q.mean_rank,2)} & {int(q.n_wins)} \\\\\n")
t += "\\hline\n\\end{tabular}\n\\end{table}\n"
write('tab_skupno.tex', t)

# 2. Wilcoxon + Holm -------------------------------------------------------------
def wil(f):
    w = pd.read_csv(f); rows = {}
    for _, r in w.iterrows():
        a, b, d, md, dz, wa, wb = r.a, r.b, r.mean_diff, r.median_diff, r.d_z, r.wins_a, r.wins_b
        if ORDER.index(a) > ORDER.index(b): a, b, d, md, dz, wa, wb = b, a, -d, -md, -dz, wb, wa
        rows[(a, b)] = (d, md, dz, wa, wb, r.p_holm, r.significant)
    return rows
wa_, wn_ = wil(S + '/wilcoxon_holm.csv'), wil(S + '/wilcoxon_holm_nonsaturated.csv')
keys = sorted(wa_, key=lambda k: (ORDER.index(k[0]), ORDER.index(k[1])))
t = src([S + '/wilcoxon_holm.csv', S + '/wilcoxon_holm_nonsaturated.csv'])
t += r"""\begin{table}[H]
\centering
\caption{Parni Wilcoxonovi testi s Holmovim popravkom na zbirki OpenML-CC18.}
\label{tab:wilcoxon}
\scriptsize
\setlength{\tabcolsep}{1.7pt}
\begin{tabular}{lrrrrlrrrrl}
\hline
 & \multicolumn{5}{c}{vseh """ + str(N) + r""" množic} & \multicolumn{5}{c}{""" + str(N_NS) + r""" nenasičenih množic} \\
Par algoritmov & povpr. & med. & $d_z$ & zmage & $p_\mathrm{Holm}$ & povpr. & med. & $d_z$ & zmage & $p_\mathrm{Holm}$ \\
\hline
"""
for k in keys:
    row = f"{IME[k[0]]} -- {IME[k[1]]}"
    for W in (wa_, wn_):
        d, md, dz, x, y, p, s_ = W[k]
        row += f" & {n(d)} & {n(md)} & {n(dz, 2)} & {int(x)}:{int(y)} & {e(p)}{'$^{*}$' if s_ else ''}"
    t += row + " \\\\\n"
t += "\\hline\n\\end{tabular}\n\\end{table}\n"
write('tab_wilcoxon.tex', t.replace('Naključni gozd', 'Nakl.\\ gozd'))

# 3. Časi ------------------------------------------------------------------------
# Oznake naprav po slovensko (CPE, GPE); izvedbi H100 imenujemo kot v besedilu (PCIe, SXM),
# v oklepaju pa navedemo še zapis iz stolpca device (H100 80GB HBM3 je izvedba SXM).
dev = df.groupby('algorithm').device.agg(lambda s: 'CPE (8 jeder)' if s.mode()[0].startswith('cpu') else 'GPE (H100)')
gpus = sorted(d.replace('cuda: NVIDIA ', '') for d in df.device.unique() if d.startswith('cuda'))
IZVEDBA = {'H100 PCIe': 'PCIe', 'H100 80GB HBM3': 'SXM'}
assert set(gpus) <= set(IZVEDBA), gpus
gpus = sorted(gpus, key=lambda g: IZVEDBA[g])
# Skupnih časov ne navajamo: zagon cc18_boost_lr005 ima zastala učenja (skupno vozlišče
# z drugimi opravili; PROVENANCE.md), zato so za XGBoost in LightGBM uporabne le mediane.
df['ms_na_primer'] = 1000 * df.inference_time_s / df.n_test
ms = df.groupby('algorithm').ms_na_primer.median()
t = src([S + '/overall.csv', R + '/results.csv'])
t += r"""\begin{table}[H]
\centering
\caption{Časovna zahtevnost algoritmov na zbirki OpenML-CC18: mediane čez """ + str(N_FITS) + r""" učenj posameznega algoritma. Čas napovedovanja velja za celoten testni del, zadnji stolpec pa za en testni primer.}
\label{tab:casi}
\footnotesize
\begin{tabular}{llrrr}
\hline
Algoritem & naprava & učenje [s] & napovedovanje [s] & na primer [ms] \\
\hline
"""
for _, r in ov.sort_values('train_time_median_s', ascending=False).iterrows():
    t += (f"{IME[r.algorithm]} & {dev[r.algorithm]} & {n(r.train_time_median_s,3)} & {n(r.inference_time_median_s,3)} & "
          f"{n(ms[r.algorithm],3)} \\\\\n")
t += "\\hline\n\\end{tabular}\n\\end{table}\n"
write('tab_casi.tex', t)

# 4. Po množicah (longtable) -------------------------------------------------------
pv = pv.reindex(sorted(pv.index, key=str.lower))
cols = ORDER
assert not pv[cols].isna().any().any()  # sicer v besedilu dodatka razloži znak --
t = src([S + '/pivot.csv'])
head = "Podatkovna množica & " + " & ".join(IME[c].replace('Naključni gozd', 'Nakl.\\ gozd') for c in cols) + " \\\\\n"
t += r"""{\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{longtable}{>{\raggedright\arraybackslash}p{3.3cm}""" + "r" * len(cols) + r"""}
\caption{Povprečni ROC-AUC po podatkovnih množicah (povprečje čez 15 učenj).}
\label{tab:mnozice} \\[4pt]
\hline
""" + head + "\\hline\n\\endfirsthead\n\\hline\n" + head + "\\hline\n\\endhead\n\\hline\n\\endfoot\n"
for ds, r in pv.iterrows():
    vals = r[cols].astype(float); best = np.round(vals.max(), 4)
    name = ime(ds) + (r'$^{*}$' if r.saturated else '')
    cells = []
    for c in cols:
        v = vals[c]
        if np.isnan(v): cells.append('--')
        else:
            s = n(v); cells.append(r'\textbf{' + s + '}' if np.round(v, 4) == best else s)
    t += name + " & " + " & ".join(cells) + " \\\\\n"
t += "\\end{longtable}\n}\n"
write('tab_mnozice.tex', t)

# 5. Različice knjižnic: oba zagona CC18 sta tekla v istem okolju (enak pip freeze), zato
#    tabelo, ki jo iz manifest.json ustvari scripts/gen_version_table.py, vzamemo iz cc18_v3.
assert json.load(open(V3 + '/manifest.json'))['pip_freeze'] == json.load(open(V4 + '/manifest.json'))['pip_freeze']
def _pins(path):
    pf = json.load(open(path + '/manifest.json'))['pip_freeze']
    pf = pf if isinstance(pf, list) else pf.splitlines()
    return {l for l in pf if l.split('==')[0].lower() in ('scikit-learn', 'xgboost', 'lightgbm', 'catboost', 'tabpfn', 'tabicl', 'torch', 'numpy', 'pandas')}
assert _pins(V3) == _pins(BOOST) and len(_pins(V3)) >= 8, _pins(V3) ^ _pins(BOOST)
shutil.copyfile(V3 + '/summary/razlicice.tex', os.path.join(OUT, 'tab_razlicice.tex'))

# 7. Primerjava TabPFN-3 / TabPFN-3.5: cc18_v3 proti cc18_v2 (ista koda, le drug TabPFN) -----
a3 = pd.read_csv(V3 + '/results.csv')
ov3 = pd.read_csv(V3 + '/summary/overall.csv').set_index('algorithm')
a = v2('results.csv'); ov2 = v2('summary/overall.csv').set_index('algorithm')
kk = ['dataset', 'algorithm', 'fold']
mm = a3.merge(a[kk + ['roc_auc']], on=kk, suffixes=('', '_v2'))
mm['d'] = mm.roc_auc - mm.roc_auc_v2
both = mm.dropna(subset=['roc_auc', 'roc_auc_v2'])
# (tabele ni več; besedilo navaja le številke, ki jih skript izpiše spodaj)

# 8. Medic3 -----------------------------------------------------------------------
def medic(path):
    pdt = pd.read_csv(path + '/summary/per_dataset.csv').set_index('algorithm')
    res = pd.read_csv(path + '/results.csv')
    tt = pd.read_csv(path + '/summary/corrected_ttest_holm.csv')
    return pdt, res, tt
raw_t, raw_r, raw_tt = medic(M_RAW); m160_t, m160_r, m160_tt = medic(M_160)
MORDER = list(m160_t.sort_values('roc_auc_mean', ascending=False).index)
info = {}
for lab, res in (('raw', raw_r), ('160', m160_r)):
    r0 = res.iloc[0]
    info[lab] = dict(rows=int(r0.n_train + r0.n_test), n_train=int(r0.n_train), n_test=int(r0.n_test),
                     features=int(r0.n_features), classes=int(r0.n_classes), fits=len(res),
                     errors={a: str(x)[:120] for a, x in res[res.error.notna()].groupby('algorithm').error.first().items()})
# Vsaka različica ima svojo tabelo z vsemi tremi merami in časi (mentor, 2026-12); testi so v
# prilogi. Tabele razdelka imajo [H] (uporabnik, 2026-11-08).
MM = ['roc_auc', 'accuracy', 'log_loss']
def mtab(path, metric):
    return pd.read_csv(f"{path}/summary/{'' if metric == 'roc_auc' else metric + '/'}per_dataset.csv").set_index('algorithm')
def mtest(path, metric):
    return pd.read_csv(f"{path}/summary/{'' if metric == 'roc_auc' else metric + '/'}corrected_ttest_holm.csv")
MT = {lab: {k: mtab(p, k) for k in MM} for lab, p in (('raw', M_RAW), ('160', M_160))}
MP = {lab: {k: mtest(p, k) for k in MM} for lab, p in (('raw', M_RAW), ('160', M_160))}
def pm(r, metric, d=4):
    return f"{n(r[metric + '_mean'], d)} $\\pm$ {n(r[metric + '_std'], d)}"
for lab, path, fname, opis in (
        ('raw', M_RAW, 'tab_medic3_220.tex', 'vsemi 220 razredi'),
        ('160', M_160, 'tab_medic3_160.tex', '160 najpogostejšimi razredi')):
    order = list(MT[lab]['roc_auc'].sort_values('roc_auc_mean', ascending=False).index)
    num_ = '220' if lab == 'raw' else '160'
    t = src([path + '/summary/per_dataset.csv', path + '/summary/accuracy/per_dataset.csv',
             path + '/summary/log_loss/per_dataset.csv'], what=M_WHAT)
    t += r"""\begin{table}[H]
\centering
\caption{Rezultati na podatkovni množici Medic3 z """ + opis + r""": povprečje $\pm$ standardni odklon čez 15 učenj ter mediani časa učenja in napovedovanja.""" + (r""" -- označuje neuspeh vseh učenj.""" if lab == 'raw' else '') + r"""}
\label{tab:medic3-""" + num_ + r"""}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lrrrrr}
\hline
 & & & & \multicolumn{2}{c}{mediana časa [s]} \\
Algoritem & ROC-AUC & točnost & logaritemska izguba & učenje & napovedovanje \\
\hline
"""
    for algo in order:
        r = MT[lab]['roc_auc'].loc[algo]
        if r.n_failed == r.n_folds:
            t += f"{IME[algo]}" + r" & \multicolumn{1}{c}{--}" * 5 + " \\\\\n"; continue
        t += (f"{IME[algo]} & {pm(r, 'roc_auc')} & {pm(MT[lab]['accuracy'].loc[algo], 'accuracy')} & "
              f"{pm(MT[lab]['log_loss'].loc[algo], 'log_loss', 3)} & {n(r.train_time_median_s, 1)} & {n(r.inference_time_median_s, 1)} \\\\\n")
    t += "\\hline\n\\end{tabular}\n\\end{table}\n"
    write(fname, t)

def tt_rows(tt):
    rows = {}
    for _, r in tt.iterrows():
        a, b, d, wa, wb = r.a, r.b, r.mean_diff, r.wins_a, r.wins_b
        if MORDER.index(a) > MORDER.index(b): a, b, d, wa, wb = b, a, -d, wb, wa
        rows[(a, b)] = (d, wa, wb, r.p_holm, r.significant)
    return rows
t = src([p + f"/summary/{m_}corrected_ttest_holm.csv" for p in (M_RAW, M_160) for m_ in ('', 'accuracy/', 'log_loss/')], what=M_WHAT)
# Pomen stolpcev je razložen v besedilu dodatka (mentor, 2026-12: komentarji v besedilo, ne v naslov).
for lab, oznaka, napis in (('raw', 'tab:medic3-test', 'Popravljeni t-testi s Holmovim popravkom na podatkovni množici Medic3 z vsemi 220 razredi.'),
                           ('160', 'tab:medic3-test-160', 'Popravljeni t-testi s Holmovim popravkom na podatkovni množici Medic3 s 160 razredi.')):
    t += r"""\begin{table}[H]
\centering
\caption{""" + napis + r"""}
\label{""" + oznaka + r"""}
\scriptsize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{lrrlrrlrrl}
\hline
 & \multicolumn{3}{c}{ROC-AUC} & \multicolumn{3}{c}{točnost} & \multicolumn{3}{c}{logaritemska izguba} \\
Par algoritmov & razlika & zmage & $p_\mathrm{Holm}$ & razlika & zmage & $p_\mathrm{Holm}$ & razlika & zmage & $p_\mathrm{Holm}$ \\
\hline
"""
    W = {k: tt_rows(MP[lab][k]) for k in MM}
    KR = lambda x: IME[x].replace('Naključni gozd', 'Nakl.\\ gozd')
    for key in sorted(W['roc_auc'], key=lambda k: (MORDER.index(k[0]), MORDER.index(k[1]))):
        row = f"{KR(key[0])} -- {KR(key[1])}"
        for k in MM:
            d, x, y, p, s_ = W[k][key]
            row += f" & {n(d, 4)} & {int(x)}:{int(y)} & {e(p)}{'$^{*}$' if s_ else ''}"
        t += row + " \\\\\n"
    t += "\\hline\n\\end{tabular}\n\\end{table}\n"
write('tab_medic3_test.tex', t)

# 9. CD diagrami s slovenskimi oznakami ---------------------------------------------
# src.stats.cd_diagram riše 7,5 palca široko sliko, ki se v nalogi skrči na
# širino besedila in pisava postane premajhna; za nalogo jo narišemo ožjo.
import matplotlib.pyplot as plt
_subplots = plt.subplots
plt.subplots = lambda *a, figsize=None, **kw: _subplots(*a, figsize=(4.8, figsize[1] * 0.85), **kw)
for suf in ('', '_nenasicene'):
    o = ov if suf == '' else ovn
    fr = pd.read_csv(S + '/' + ('friedman.csv' if suf == '' else 'friedman_nonsaturated.csv')).iloc[0]
    mr = pd.Series(o.mean_rank.values, index=[IME[x] for x in o.algorithm])
    cd_diagram(mr, fr.CD, os.path.join(SLIKE, f'cc18_cd{suf}.png'))
    os.remove(os.path.join(SLIKE, f'cc18_cd{suf}.png'))

# 10. Dejstva za besedilo -------------------------------------------------------------
print('== CC18 (cc18_boost_lr005/combined) ==')
sd15 = df.groupby(['dataset', 'algorithm']).roc_auc.std().unstack()
print('standardni odklon ROC-AUC čez 15 učenj, mediana čez množice', sd15.median().round(4).to_dict(), 'vseh', round(sd15.stack().median(), 4))
print('ms na primer', ms.round(3).to_dict())
print('N', N, 'nasicene', N_SAT, 'nenasicene', N_NS, 'vsi uspeli', N_OK, N_OK_NS, 'ucenj/algoritem', N_FITS, 'vseh ucenj', len(df))
print('napake', int(df.error.notna().sum()), 'raw_error', int(df.raw_error.notna().sum()))
print('rangi', ov.set_index('algorithm').mean_rank.round(4).to_dict(), 'zmage', ov.set_index('algorithm').n_wins.to_dict())
print('AUC', ov.set_index('algorithm').mean_roc_auc_complete.round(4).to_dict())
print('rangi_ns', ovn.set_index('algorithm').mean_rank.round(4).to_dict(), 'AUC_ns', ovn.set_index('algorithm').mean_roc_auc_complete.round(4).to_dict())
print('friedman', pd.read_csv(S + '/friedman.csv').to_dict('records'))
print('friedman_ns', pd.read_csv(S + '/friedman_nonsaturated.csv').to_dict('records'))
for f in ('wilcoxon_holm.csv', 'wilcoxon_holm_nonsaturated.csv'):
    w = pd.read_csv(S + '/' + f)
    print(f, 'neznacilni:', [(r.a, r.b, round(r.p_holm, 4)) for r in w.itertuples() if not r.significant])
    print(f, 'tabicl/tabpfn:', [(r.a, r.b, round(r.mean_diff, 4), r.wins_a, r.wins_b, r.p_holm) for r in w.itertuples() if {r.a, r.b} == {'tabicl', 'tabpfn'}])
    print(f, 'catboost/lightgbm, lightgbm/xgboost:', [(r.a, r.b, r.p_holm) for r in w.itertuples() if {r.a, r.b} in ({'catboost', 'lightgbm'}, {'lightgbm', 'xgboost'})])
for suf, o in (('', ov), ('_ns', ovn)):
    mr = o.set_index('algorithm').mean_rank; cd = pd.read_csv(S + ('/friedman.csv' if suf == '' else '/friedman_nonsaturated.csv')).CD.iloc[0]
    print('nemenyi' + suf, 'CD', round(cd, 3), 'razlike sosednjih:', {f'{a}-{b}': round(mr[b] - mr[a], 3) for a, b in zip(mr.index[:-1], mr.index[1:])},
          'tabicl-catboost', round(mr['catboost'] - mr['tabicl'], 3), 'catboost-lightgbm', round(mr['lightgbm'] - mr['catboost'], 3), 'lightgbm-rf', round(mr['random_forest'] - mr['lightgbm'], 3))
rk = pd.read_csv(S + '/ranks.csv').set_index('dataset')
win = rk.eq(rk.min(axis=1), axis=0)
for ds in rk.index[win[TREES].any(axis=1)]:
    print('drevo 1. mesto:', ds, [c for c in rk.columns if win.loc[ds, c]], pv.loc[ds, ORDER].round(4).to_dict())
fm = pv[['tabicl', 'tabpfn']].max(axis=1); tr = pv[TREES].max(axis=1)
adv = (fm - tr).dropna().sort_values()
print('FM prednost top:', adv.tail(5).round(4).to_dict()); print('FM prednost dno:', adv.head(5).round(4).to_dict())
print('FM > drevesa na', int((adv > 0).sum()), 'od', len(adv), '| enako na 4 decimalke:', int((adv.round(4) == 0).sum()))
dd = (pv.tabicl - pv.tabpfn).dropna()
print('tabicl-tabpfn |d| mediana', round(dd.abs().median(), 5), 'ekstremi', dd.sort_values().iloc[[0, 1, -2, -1]].round(4).to_dict())
print('CatBoost skupaj h', round(float(ov.set_index('algorithm').loc['catboost', ['train_time_total_s', 'inference_time_total_s']].sum()) / 3600, 1))
print('mediane', ov.set_index('algorithm')[['train_time_median_s', 'inference_time_median_s']].round(4).to_dict())
print('CIFAR_10', pv.loc['CIFAR_10', ORDER].round(4).to_dict())
# Šest množic mfeat opisuje iste števke (OpenML 12, 14, 16, 18, 20, 22): preverba, da izidi
# parnih testov niso odvisni od tega, da jih štejemo kot šest neodvisnih množic.
from src.stats import wilcoxon_holm
for lab_, q_ in (('vse', pv), ('nenasičene', pv[~pv.saturated])):
    g_ = q_[ORDER].groupby(['mfeat' if d.startswith('mfeat') else d for d in q_.index]).mean()
    w0_, w1_ = wilcoxon_holm(q_[ORDER], 0.05), wilcoxon_holm(g_, 0.05)
    print('mfeat kot ena množica,', lab_, f'{len(q_)} -> {len(g_)}, isti značilni pari:',
          bool((w0_.significant == w1_.significant).all()), '| neznačilni:',
          [(r.a, r.b, round(r.p_holm, 3)) for r in w1_[~w1_.significant].itertuples()])
print('== TabPFN-3 / 3.5 (cc18_v3 proti cc18_v2) ==')
pd2 = a[a.error.isna()].groupby(['dataset', 'algorithm']).roc_auc.mean().unstack()
pv3 = pd.read_csv(V3 + '/summary/pivot.csv').set_index('dataset')
up = (pv3.tabpfn - pd2.tabpfn).dropna()
print('TabPFN-3.5 > TabPFN-3 na', int((up > 0).sum()), 'od', len(up), '| mediana', round(up.median(), 4), 'ekstremi', up.sort_values().iloc[[0, 1, -2, -1]].round(4).to_dict())
for algo in ('random_forest', 'tabicl', 'xgboost'):
    x = both[(both.algorithm == algo) & (both.d != 0)]
    print(algo, 'spremenjenih', len(x), 'max', round(x.d.abs().max(), 6) if len(x) else 0)
print('cc18_v3 rangi:', ov3.mean_rank.round(3).to_dict())
w2 = v2('summary/wilcoxon_holm.csv')
print('cc18_v2 tabicl-tabpfn:', w2[(w2.a.isin(['tabicl', 'tabpfn'])) & (w2.b.isin(['tabicl', 'tabpfn']))].to_dict('records'))
print('cc18_v2 rangi:', ov2.mean_rank.round(3).to_dict(), 'zmage', ov2.n_wins.to_dict())
print('== Medic3 ==')
print('info', info)
for lab, tab in (('raw', raw_t), ('160', m160_t)):
    print(lab, tab[['roc_auc_mean', 'roc_auc_std', 'n_failed', 'train_time_median_s', 'inference_time_median_s']].round(4).to_dict('index'))
for lab, tt in (('raw', raw_tt), ('160', m160_tt)):
    print(lab, 'parov', len(tt), 'znacilnih', int(tt.significant.sum()),
          'najsibkejsi', tt.sort_values('p_holm').iloc[-1][['a', 'b', 'mean_diff', 'wins_a', 'wins_b', 't', 'p_holm']].to_dict())
for lab, res in (('raw', raw_r), ('160', m160_r)):
    lg = res[res.algorithm == 'lightgbm'].roc_auc
    print('   LightGBM vseh 15 ucenj', lab, 'min', round(lg.min(), 4), 'max', round(lg.max(), 4))

# 11. Dodatni meri: točnost in logaritemska izguba -----------------------------------
# metrics.csv naredi scripts/compute_metrics.py iz shranjenih napovedi (brez ponovnega
# učenja), povzetke in teste pa src.summary / src.stats z --metric v summary/<metrika>/.
MET = ['accuracy', 'log_loss']
MLAB = {'roc_auc': 'ROC-AUC', 'accuracy': 'točnost', 'log_loss': 'log. izguba'}
def msum(metric, f): return pd.read_csv(f"{S}/{metric}/{f}")
info_m = json.load(open(R + '/metrics_info.json'))
mov = {m: msum(m, 'overall.csv').set_index('algorithm') for m in MET}
movn = {m: msum(m, 'overall_nonsaturated.csv').set_index('algorithm') for m in MET}
assert all(mov[m][f'mean_{m}_complete'].notna().all() for m in MET), 'povprečja le na vseh množicah'
t = src([S + f'/{m}/{f}' for m in MET for f in ('overall.csv', 'overall_nonsaturated.csv')]
        + [R + '/metrics.csv'])
t += r"""\begin{table}[H]
\centering
\caption{Točnost in logaritemska izguba na zbirki OpenML-CC18: povprečje čez podatkovne množice in povprečni rang.}
\label{tab:metrike}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrrrr}
\hline
 & \multicolumn{4}{c}{vseh """ + str(N) + r""" množic} & \multicolumn{4}{c}{""" + str(N_NS) + r""" nenasičenih množic} \\
 & \multicolumn{2}{c}{točnost} & \multicolumn{2}{c}{log. izguba} & \multicolumn{2}{c}{točnost} & \multicolumn{2}{c}{log. izguba} \\
Algoritem & povpr. & rang & povpr. & rang & povpr. & rang & povpr. & rang \\
\hline
"""
for algo in ORDER:
    cells = []
    for tab in (mov, movn):
        for m in MET:
            cells += [n(tab[m].loc[algo, f'mean_{m}_complete']), n(tab[m].loc[algo, 'mean_rank'], 2)]
    t += IME[algo] + ' & ' + ' & '.join(cells) + ' \\\\\n'
t += "\\hline\n\\end{tabular}\n\\end{table}\n"
write('tab_metrike.tex', t)

mraw = {m: MT['raw'][m] for m in MET}; m160 = {m: MT['160'][m] for m in MET}

print('== Dodatni meri ==')
print('metrics_info CC18', {k: info_m[k] for k in ('fits', 'fits_scored', 'max_abs_roc_auc_diff', 'max_row_sum_error')},
      info_m['computed_by'])
for path in (M_RAW, M_160):
    mi = json.load(open(path + '/metrics_info.json'))
    print('metrics_info', path, {k: mi[k] for k in ('fits', 'fits_scored', 'max_abs_roc_auc_diff')})
for m in MET:
    for lab, tab, suf in (('72', mov, ''), ('ns', movn, '_nonsaturated')):
        o = tab[m].sort_values('mean_rank')
        print(m, lab, 'rangi', o.mean_rank.round(4).to_dict(), 'povpr', o[f'mean_{m}_complete'].round(4).to_dict(),
              'zmage', o.n_wins.to_dict())
        fr = msum(m, f'friedman{suf}.csv').iloc[0]
        print('  friedman', {k: fr[k] for k in ('chi2_F', 'F_F', 'df1', 'df2', 'p_F', 'CD', 'reject_H0')})
        w = msum(m, f'wilcoxon_holm{suf}.csv')
        print('  neznacilni:', [(r.a, r.b, round(r.p_holm, 4)) for r in w.itertuples() if not r.significant])
        print('  tabicl/tabpfn:', [(r.a, r.b, round(r.mean_diff, 4), r.wins_a, r.wins_b, r.p_holm) for r in w.itertuples() if {r.a, r.b} == {'tabicl', 'tabpfn'}])
        fmt = w[(w.a.isin(['tabpfn', 'tabicl']) ^ w.b.isin(['tabpfn', 'tabicl']))]
        print('  FM proti drevesom vsi znacilni:', bool(fmt.significant.all()), 'najvecji p_holm', fmt.p_holm.max())
        mr = tab[m].mean_rank
        print('  nemenyi: tabicl-catboost', round(mr['catboost'] - mr['tabicl'], 3), 'CD', round(fr.CD, 3))
for lab, path, tabs in (('raw', M_RAW, mraw), ('160', M_160, m160)):
    for m in MET:
        print('Medic3', lab, m, tabs[m][[f'{m}_mean', f'{m}_std', 'n_failed']].round(4).to_dict('index'))
        tt = pd.read_csv(f"{path}/summary/{m}/corrected_ttest_holm.csv")
        print('   neznacilni:', [(r.a, r.b, round(r.mean_diff, 4), r.wins_a, r.wins_b, round(r.p_holm, 4)) for r in tt.itertuples() if not r.significant])
        print('   tabpfn/catboost:', [(r.a, r.b, round(r.mean_diff, 4), r.wins_a, r.wins_b, round(r.p_holm, 4)) for r in tt.itertuples() if {r.a, r.b} == {'tabpfn', 'catboost'}])

# 11b. Občutljivost na nastavitve XGBoosta in LightGBM: privzete, 0,05/200 (glavni protokol)
#      in 0,05/500. Obe števili dreves poročamo vedno skupaj, nikoli le boljše.
def set_means(path, algo):
    q = pd.read_csv(path); q = q[q.algorithm == algo]
    return q.groupby('dataset')[MM].mean().mean()
SETTINGS = [('privzete', None), ('\\num{0.05} / 200', '_lr005_n200'), ('\\num{0.05} / 500', '_lr005_n500')]
NASTAV = {}
for base in ('xgboost', 'lightgbm'):
    for label, suffix in SETTINGS:
        for lab, new, old in (('cc18', BOOST, R_DEF), ('raw', RUNS + '/medic3_raw_boost_lr005', RUNS + '/medic3_raw_v2/combined'),
                              ('160', RUNS + '/medic3_160_boost_lr005', RUNS + '/medic3_160_v2/combined')):
            f = (old if suffix is None else new) + '/metrics.csv'
            NASTAV[(base, label, lab)] = set_means(f, base if suffix is None else base + suffix)
for base in ('xgboost', 'lightgbm'):  # vrstica 0,05/200 mora biti ista kot v glavnih tabelah
    for k in MM:
        main = pd.read_csv(R + '/metrics.csv'); main = main[main.algorithm == base].groupby('dataset')[k].mean().mean()
        assert abs(NASTAV[(base, SETTINGS[1][0], 'cc18')][k] - main) < 1e-12
t = src([RUNS + '/{cc18,medic3_raw,medic3_160}_boost_lr005/metrics.csv', RUNS + '/{cc18_v4,medic3_raw_v2,medic3_160_v2}/combined/metrics.csv'],
        what='privzete nastavitve iz combined/ zadnjih treh, različici s stopnjo učenja 0,05 iz prvih treh zagonov')
t += r"""\begin{table}[H]
\centering
\caption{XGBoost in LightGBM pri privzetih nastavitvah in pri stopnji učenja \num{0.05} z 200 oziroma 500 drevesi: povprečja mer čez """ + str(N) + r""" množic zbirke OpenML-CC18 in čez 15 učenj na podatkovni množici Medic3.}
\label{tab:nastavitve}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llrrrrrrr}
\hline
 & & \multicolumn{3}{c}{OpenML-CC18} & \multicolumn{2}{c}{Medic3, 220 razredov} & \multicolumn{2}{c}{Medic3, 160 razredov} \\
Algoritem & nastavitve & ROC-AUC & točnost & log.\ izg. & ROC-AUC & točnost & ROC-AUC & točnost \\
\hline
"""
for base in ('xgboost', 'lightgbm'):
    for i, (label, _) in enumerate(SETTINGS):
        c, r_, h = (NASTAV[(base, label, x)] for x in ('cc18', 'raw', '160'))
        t += (f"{IME[base] if i == 0 else ''} & {label} & {n(c.roc_auc)} & {n(c.accuracy)} & {n(c.log_loss)} & {n(r_.roc_auc)} & "
              f"{n(r_.accuracy)} & {n(h.roc_auc)} & {n(h.accuracy)} \\\\\n")
t += "\\hline\n\\end{tabular}\n\\end{table}\n"
write('tab_nastavitve.tex', t)

# 12. Materiali: lastnosti podatkovnih množic ----------------------------------------------
# results/datasets/<nabor>.csv naredi scripts/describe_datasets.py iz podatkov, kot jih
# naloži benchmark (koda 428167b, izhodi 92b1941).
DS = 'results/datasets'
props = pd.read_csv(DS + '/cc18.csv', dtype={'dataset_id': str})
props['categorical_share'] = props.n_categorical / props.n_features
assert len(props) == N and set(props.dataset) == set(pv.index)
def num(x, d):
    return f"\\num{{{int(round(x))}}}" if d == 0 and float(x).is_integer() else f"\\num{{{x:.{max(d, 1)}f}}}"
DESC = [('število primerov', 'n_rows', 0, 1), ('število atributov', 'n_features', 0, 1),
        ('število razredov', 'n_classes', 0, 1), ('delež kategoričnih atributov', 'categorical_share', 2, 1),
        ('delež manjkajočih vrednosti [\\%]', 'missing_share', 1, 100),
        ('razmerje najmanjšega in največjega razreda', 'imbalance_ratio', 3, 1)]
t = src([DS + '/cc18.csv'], what='scripts/describe_datasets.py, podatki, kot jih naloži benchmark')
t += r"""\begin{table}[htbp]
\centering
\caption{Lastnosti """ + str(N) + r""" podatkovnih množic zbirke OpenML-CC18: najmanjša vrednost, mediana in največja vrednost čez množice.}
\label{tab:cc18-opis}
\small
\begin{tabular}{lrrr}
\hline
Lastnost & najmanj & mediana & največ \\
\hline
"""
for label, col, d, scale in DESC:
    s = props[col] * scale
    t += f"{label} & {num(s.min(), d)} & {num(s.median(), d)} & {num(s.max(), d)} \\\\\n"
t += "\\hline\n\\end{tabular}\n\\end{table}\n"
write('tab_cc18_opis.tex', t)

# Priloga: lastnosti vseh 72 množic.
t = src([DS + '/cc18.csv'], what='scripts/describe_datasets.py, podatki, kot jih naloži benchmark')
head = "Podatkovna množica & ID & primeri & atributi & kat. & razredi & manjk.\\ [\\%] \\\\\n"
t += r"""{\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{longtable}{>{\raggedright\arraybackslash}p{4.6cm}rrrrrr}
\caption{Lastnosti podatkovnih množic zbirke OpenML-CC18.}
\label{tab:cc18-lastnosti} \\[4pt]
\hline
""" + head + "\\hline\n\\endfirsthead\n\\hline\n" + head + "\\hline\n\\endhead\n\\hline\n\\endfoot\n"
for _, r in props.sort_values('dataset', key=lambda s: s.str.lower()).iterrows():
    name = ime(r.dataset)
    miss = '0' if r.missing_share == 0 else f"\\num{{{100 * r.missing_share:.2f}}}"
    t += (f"{name} & {r.dataset_id} & \\num{{{r.n_rows}}} & \\num{{{r.n_features}}} & {r.n_categorical} & "
          f"{r.n_classes} & {miss} \\\\\n")
t += "\\end{longtable}\n}\n"
write('tab_cc18_lastnosti.tex', t)

# Slika: velikost množic. Barvi sta reži 1 in 2 kategorične palete (modra, oranžna), ki
# sta preverjeni za razsevne diagrame; obliki znaka vrsto množice ločita tudi v sivinah.
C1, C2, INK, MUTED, GRID, AXIS = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e1e0d9', '#c3c2b7'
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED})
fig, ax = _subplots(figsize=(5.4, 3.3))
binary = props.n_classes == 2
for mask, col, mk, lab in ((binary, C1, 'o', 'binarne'), (~binary, C2, '^', 'z več razredi')):
    ax.scatter(props.n_rows[mask], props.n_features[mask], s=26, c=col, marker=mk, edgecolors='white',
               linewidths=0.6, label=f'{lab} ({int(mask.sum())})', zorder=3)
ax.set_xscale('log'); ax.set_yscale('log')
fmt = FuncFormatter(lambda v, _: f'{v:,.0f}'.replace(',', ' '))
ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
# Meja 10 000 velja za učne primere (kontekst); pri petkratnem preverjanju je to 12 500 primerov.
ax.axvline(12500, color=MUTED, lw=1.0, ls='--', zorder=1); ax.axhline(500, color=MUTED, lw=1.0, ls='--', zorder=1)
ax.text(12500 * 1.08, 2.6, 'TabPFN v2: do 10 000\nučnih primerov', color=MUTED, fontsize=7.5, va='bottom')
ax.text(420, 500 * 1.12, 'TabPFN v2: do 500 atributov', color=MUTED, fontsize=7.5, va='bottom')
for name, dx, dy, ha in (('CIFAR_10', -0.12, 0, 'right'), ('numerai28.6', 0, 0.16, 'center')):
    r = props.set_index('dataset').loc[name]
    ax.annotate(name, (r.n_rows, r.n_features), fontsize=7.5, color=INK,
                xytext=(r.n_rows * 10 ** dx, r.n_features * 10 ** dy), ha=ha, va='center')
ax.set_xlabel('število primerov'); ax.set_ylabel('število atributov')
ax.set_xlim(350, 2e5); ax.set_ylim(2, 6000)
ax.grid(True, which='major', color=GRID, lw=0.5, zorder=0)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc='upper left', fontsize=8, handletextpad=0.3)
fig.tight_layout()
fig.savefig(os.path.join(SLIKE, 'cc18_velikosti.pdf'))
plt.close(fig)

print('== Materiali (results/datasets) ==')
print('binarnih', int(binary.sum()), '| vsaj en kategoricni', int((props.n_categorical > 0).sum()),
      '| samo kategoricni', int((props.n_categorical == props.n_features).sum()),
      '| z manjkajocimi', int((props.missing_share > 0).sum()), 'najvec %', round(100 * props.missing_share.max(), 2),
      props.loc[props.missing_share.idxmax(), 'dataset'])
n_train = props.dataset.map(df.groupby('dataset').n_train.max())
over = {'ucnih primerov > 10000': n_train > 10000, 'atributov > 500': props.n_features > 500,
        'razredov > 10': props.n_classes > 10}
print({k: (int(v.sum()), sorted(props.dataset[v])) for k, v in over.items()})
print('zunaj obmocja TabPFN v2 (katerakoli meja):', int(np.logical_or.reduce(list(over.values())).sum()))
print('ekstremi', {c: (props.loc[props[c].idxmax(), 'dataset'], props[c].max()) for c in ('n_rows', 'n_features', 'n_classes')},
      'najmanj primerov', props.n_rows.min(), sorted(props.dataset[props.n_rows == props.n_rows.min()]))
print('razmerje razredov min', round(props.imbalance_ratio.min(), 4), props.loc[props.imbalance_ratio.idxmin(), 'dataset'])
for f in ('medic3', 'medic3_160'):
    print(f, pd.read_csv(f'{DS}/{f}.csv').iloc[0].to_dict())

# 13. Poskus uglaševanja (zagon cc18_xgb_tuned) ------------------------------------------
# Vse številke iz summary/tuning_* (scripts/analyze_tuning.py, koda 428167b, izhodi 92b1941),
# ki uglašeni XGBoost primerja z rezultati glavnega protokola (cc18_boost_lr005/combined) in s
# privzetim XGBoostom (cc18_v4/combined) na istih foldih.
TU = RUNS + '/cc18_xgb_tuned/summary'
IME_T = dict(IME, xgboost_tuned='XGBoost (uglašeni)')
tov = pd.read_csv(TU + '/tuning_overall.csv'); twh = pd.read_csv(TU + '/tuning_wilcoxon_holm.csv')
tpd = pd.read_csv(TU + '/tuning_per_dataset.csv').set_index('dataset')
def tsub(metric, subset): return tov[(tov.metric == metric) & (tov.subset == subset)].set_index('algorithm')
a68, a36 = tsub('roc_auc', 'vsi'), tsub('roc_auc', 'nenasičeni')
w68 = twh[(twh.metric == 'roc_auc') & (twh.subset == 'vsi')].set_index('b')
N_T, N_T36 = int(a68.n.iloc[0]), int(a36.n.iloc[0])
# [H] kot pri tabelah Medic3: stoji natanko za odstavkom, ki jo opisuje, in ga ne
# preseka na prelomu strani (uporabnik, 2026-11-09).
t = src([TU + '/tuning_overall.csv', TU + '/tuning_per_dataset.csv', TU + '/tuning_wilcoxon_holm.csv'],
        what='scripts/analyze_tuning.py: zagon cc18_xgb_tuned proti cc18_boost_lr005/combined, isti foldi')
t += r"""\begin{table}[H]
\centering
\caption{Uglašeni XGBoost in algoritmi glavnega protokola na """ + str(N_T) + r""" podatkovnih množicah poskusa uglaševanja.}
\label{tab:uglasevanje}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{lrrrrrrrrrl}
\hline
 & \multicolumn{3}{c}{""" + str(N_T) + r""" množic} & \multicolumn{3}{c}{""" + str(N_T36) + r""" nenasičenih} & \multicolumn{4}{c}{uglašeni XGBoost proti} \\
Algoritem & povpr. & med. & rang & povpr. & med. & rang & med. & zmage & $d_z$ & $p_\mathrm{Holm}$ \\
\hline
"""
for algo in a68.sort_values('mean_rank').index:
    cells = [n(a68.loc[algo, 'mean']), n(tpd[algo].median()), n(a68.loc[algo, 'mean_rank'], 2),
             n(a36.loc[algo, 'mean']), n(tpd.loc[~tpd.saturated, algo].median()), n(a36.loc[algo, 'mean_rank'], 2)]
    if algo in w68.index:
        r = w68.loc[algo]
        cells += [ns((tpd.xgboost_tuned - tpd[algo]).median()), f"{int(r.wins_a)}:{int(r.wins_b)}", ns(r.d_z, 2),
                  e(r.p_holm) + ('$^{*}$' if r.significant else '')]
    else:
        cells += ['--', '--', '--', '--']
    t += IME_T[algo] + ' & ' + ' & '.join(cells) + ' \\\\\n'
t += "\\hline\n\\end{tabular}\n\\end{table}\n"
write('tab_uglasevanje.tex', t)

# Dobiček uglaševanja po množicah (mentor, 2026-12: tudi po točnosti in z vizualizacijo).
def per_set(path, algo, metric):
    d_ = pd.read_csv(path); return d_[d_.algorithm == algo].groupby('dataset')[metric].mean()
GAIN = pd.DataFrame({k: per_set(RUNS + '/cc18_xgb_tuned/metrics.csv', 'xgboost_tuned', k)
                        - per_set(R + '/metrics.csv', 'xgboost', k) for k in ('roc_auc', 'accuracy')}).loc[tpd.index]
assert abs(GAIN.roc_auc - (tpd.xgboost_tuned - tpd.xgboost)).max() < 1e-12

fig, axes = _subplots(1, 2, figsize=(5.6, 2.7))
sat_ = tpd.saturated.astype(bool)
for ax, k, lab in zip(axes, ('roc_auc', 'accuracy'), ('ROC-AUC', 'točnost')):
    g = GAIN[k].sort_values(); x = np.arange(1, len(g) + 1); sm = sat_.loc[g.index].values
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.vlines(x, 0, g.values, color=GRID, lw=1.4, zorder=2)
    for mask, col, mk, name in ((~sm, C1, 'o', 'nenasičene'), (sm, C2, '^', 'nasičene')):
        ax.scatter(x[mask], g.values[mask], s=15, c=col, marker=mk, edgecolors='white', linewidths=0.4, zorder=3,
                   label=f'{name} ({int(mask.sum())})')
    ax.set_title(lab, fontsize=9, color=INK, loc='left')
    ax.set_xlabel('množice, urejene po razliki'); ax.set_xlim(0, len(g) + 1); ax.set_xticks([])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: '0' if abs(v) < 1e-9 else f'{v:+.2f}'.replace('.', ',').replace('-', '−')))
    ax.grid(True, axis='y', color=GRID, lw=0.5, zorder=0)
    for s_ in ('top', 'right', 'bottom'): ax.spines[s_].set_visible(False)
axes[0].set_ylabel('uglašeni − glavni')
axes[0].legend(frameon=False, loc='upper left', fontsize=8, handletextpad=0.2)
fig.tight_layout(w_pad=1.5)
fig.savefig(os.path.join(SLIKE, 'uglasevanje_dobicek.pdf'))
plt.close(fig)

# Katere vrednosti mreže zmagujejo (tipična odstopanja od privzetih nastavitev).
tw = pd.read_csv(TU + '/tuning_winners.csv')
PAR = [('learning_rate', 'stopnja učenja', [0.3, 0.1, 0.03, 0.01]), ('n_estimators', 'število dreves', [100, 200, 500, 1000]),
       ('min_child_weight', 'najmanjša vsota drugih odvodov v listu', [1, 4]),
       ('colsample_bylevel', 'delež atributov na nivo', [1, 0.5]), ('subsample', 'delež primerov na drevo', [1, 0.8])]
t = src([TU + '/tuning_winners.csv'], what='scripts/analyze_tuning.py; zmagovalna nastavitev vsake zunanje delitve')
t += r"""\begin{table}[H]
\centering
\caption{Vrednosti hiperparametrov v zmagovalnih nastavitvah: delež zunanjih delitev, v katerih je bila izbrana posamezna vrednost. Privzeta vrednost je v krepkem tisku.}
\label{tab:zmagovalci}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llrr}
\hline
Hiperparameter & vrednost & nenasičene [\%] & nasičene [\%] \\
\hline
"""
for par, label, values in PAR:
    for i, v in enumerate(values):
        sh = []
        for sset in ('nenasičeni', 'nasičeni'):
            q = tw[(tw.subset == sset) & (tw.parameter == par)]
            sh.append(100 * q.loc[np.isclose(q.value.astype(float), v), 'count'].sum() / q.n_folds.iloc[0])
        vs = f"\\num{{{v:g}}}"
        t += f"{label if i == 0 else ''} & {r'{' + chr(92) + 'bfseries ' + vs + '}' if i == 0 else vs} & {sh[0]:.0f} & {sh[1]:.0f} \\\\\n"
t += "\\hline\n\\end{tabular}\n\\end{table}\n"
write('tab_zmagovalci.tex', t)

print('== Uglaševanje (cc18_xgb_tuned/summary) ==')
for k in ('roc_auc', 'accuracy'):
    for nm, q in (('vse', GAIN[k]), ('nenas', GAIN.loc[~sat_, k]), ('nas', GAIN.loc[sat_, k])):
        print('dobicek', k, nm, 'povp', round(q.mean(), 4), 'med', round(q.median(), 4), 'kvartila', q.quantile([.25, .75]).round(4).tolist(),
              'boljsi', int((q > 0).sum()), 'slabsi', int((q < 0).sum()), 'min', q.idxmin(), round(q.min(), 4), 'max', q.idxmax(), round(q.max(), 4))
for metric in ('roc_auc', 'accuracy', 'log_loss'):
    for subset in ('vsi', 'nenasičeni', 'nasičeni'):
        s = tsub(metric, subset)
        print(metric, subset, 'povprecje', s['mean'].round(4).to_dict(), 'rang', s.mean_rank.round(2).to_dict())
print(twh[['metric', 'subset', 'b', 'mean_diff', 'wins_a', 'wins_b', 'p_holm']].round(5).to_string())
d = tpd.xgboost_tuned - tpd.xgboost
print('uglaseni - glavni: najvecji', d.sort_values().tail(4).round(4).to_dict(), 'najmanjsi', d.sort_values().head(3).round(4).to_dict())
print('uglaseni pred TabPFN-3.5:', (tpd.xgboost_tuned - tpd.tabpfn)[tpd.xgboost_tuned > tpd.tabpfn].round(5).to_dict(),
      'nasicena:', tpd.saturated[tpd.xgboost_tuned > tpd.tabpfn].to_dict())
print(open(TU + '/tuning_report.txt', encoding='utf-8').read())

# 14. Test uhajanja (zagoni cc18_leakage, cc18_leakage_ext in medic3_160_leakage) ------------
# Vnaprej določena analiza: summary/leakage_tests.csv (scripts/analyze_leakage.py, koda
# 1186a57, rezultat 0bdf444; zasnova DESIGN.md) = skupina A, 34 nenasičenih množic.
# Razširitev po mentorjevem pregledu (zasnova cc18_leakage_ext/DESIGN.md, določena 2026-12-21
# pred zagonom, koda 5e822e9; analiza 7c9e5f7, izhodi 2f18119): skupina B = 29 nasičenih
# (summary/leakage_saturated_tests.csv), skupina C = vseh 64 (34 + 29 + CIFAR_10,
# summary/leakage_all_tests.csv). Velikosti učinka (d_z, delež izgubljene prednosti) so pri A
# izračunane po testu, pri B in C določene vnaprej; delež pri B po zasnovi ni računan.
# Raziskovalni del (post hoc): cc18_leakage/summary/leakage_exploratory*.csv
# (scripts/explore_leakage.py, koda 428167b, izhodi 92b1941).
LK = RUNS + '/cc18_leakage/summary'; LKE = RUNS + '/cc18_leakage_ext/summary'
lt = pd.read_csv(LK + '/leakage_tests.csv')
LGROUPS = [(lt, f"{int(lt.n.iloc[0])} nenasičenih množic (glavni test)"),
           (pd.read_csv(LKE + '/leakage_saturated_tests.csv'), None),
           (pd.read_csv(LKE + '/leakage_all_tests.csv'), None)]
N_LA, N_LB, N_LC = (int(g.n.iloc[0]) for g, _ in LGROUPS)
assert N_LC == N_LA + N_LB + 1  # + CIFAR_10, edina nenasičena množica razširitve
LGROUPS[1] = (LGROUPS[1][0], f"{N_LB} nasičenih množic")
LGROUPS[2] = (LGROUPS[2][0], f"vseh {N_LC} množic")
ARM = {'monotone': 'monotona', 'monotone_noise': 's šumom'}
SKLEP = {True: 'da', False: 'ne'}
LWHAT_ = ('scripts/analyze_leakage.py, vnaprej določena analiza in njena vnaprej določena razširitev; '
          'referenca medic3_160_leakage')
# Tabela 1: absolutne vrednosti. Kontrola (CatBoost) je v vrsticah obeh modelov ista.
def lpd(f): return pd.read_csv(f)
LPD = [(lpd(LK + '/leakage_per_dataset.csv'), f"{N_LA} nenasičenih množic"),
       (lpd(LKE + '/leakage_saturated_per_dataset.csv'), f"{N_LB} nasičenih množic"),
       (lpd(LKE + '/leakage_all_per_dataset.csv'), f"vseh {N_LC} množic"),
       (lpd(LK + '/leakage_reference.csv'), "Medic3 s 160 razredi")]
t = src([LK + '/leakage_per_dataset.csv', LKE + '/leakage_saturated_per_dataset.csv', LKE + '/leakage_all_per_dataset.csv',
         LK + '/leakage_reference.csv'], what=LWHAT_)
t += r"""\begin{table}[H]
\centering
\caption{Test uhajanja: povprečni ROC-AUC na izvirnih podatkih in na obeh spremenjenih kopijah ter prednost temeljnega modela pred CatBoostom.}
\label{tab:uhajanje-auc}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrrr}
\hline
 & \multicolumn{3}{c}{ROC-AUC} & \multicolumn{3}{c}{prednost pred CatBoostom} \\
Model & izvirna & monotona & s šumom & izvirna & monotona & s šumom \\
\hline
"""
LEAD = {}
for tab, label in LPD:
    t += f"\\multicolumn{{7}}{{l}}{{\\emph{{{label}}}}} \\\\\n"
    c = tab[tab.model == 'tabpfn'].groupby('arm')[['control_auc_original', 'control_auc_arm']].mean()
    ctrl = [c.control_auc_original.iloc[0], c.loc['monotone', 'control_auc_arm'], c.loc['monotone_noise', 'control_auc_arm']]
    t += "CatBoost & " + " & ".join(n(x) for x in ctrl) + " & -- & -- & -- \\\\\n"
    for mod in ('tabpfn', 'tabicl'):
        q = tab[tab.model == mod].groupby('arm')[['auc_original', 'auc_arm']].mean()
        val = [q.auc_original.iloc[0], q.loc['monotone', 'auc_arm'], q.loc['monotone_noise', 'auc_arm']]
        LEAD[(label, mod)] = [a_ - b_ for a_, b_ in zip(val, ctrl)]
        t += f"{IME[mod]} & " + " & ".join(n(x) for x in val) + " & " + " & ".join(ns(x) for x in LEAD[(label, mod)]) + " \\\\\n"
t += "\\hline\n\\end{tabular}\n\\end{table}\n"
write('tab_uhajanje_auc.tex', t)

# Tabela 2: test.
ref = pd.read_csv(LK + '/leakage_reference.csv')
t = src([LK + '/leakage_tests.csv', LKE + '/leakage_saturated_tests.csv', LKE + '/leakage_all_tests.csv'], what=LWHAT_)
t += r"""\begin{table}[H]
\centering
\caption{Test uhajanja: statistika razlike $\Delta$ čez podatkovne množice.}
\label{tab:uhajanje}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{llrrrrrllc}
\hline
 & & \multicolumn{3}{c}{$\Delta$} & & & & & \\
Model & kopija & povpr. & mediana & kvartila & $\Delta > 0$ & $d_z$ & $p_\mathrm{Holm}$ & $p_\mathrm{Medic3}$ & skladno \\
\hline
"""
for tab, label in LGROUPS:
    t += f"\\multicolumn{{10}}{{l}}{{\\emph{{{label}}}}} \\\\\n"
    for _, r in tab.iterrows():
        consistent = bool(r.significant) and r.reference_p_below_median < 0.05
        t += (f"{IME[r.model]} & {ARM[r.arm]} & {n(r.mean_delta)} & {n(r.median_delta)} & {n(r.q1_delta)} / {n(r.q3_delta)} & "
              f"{int(r.n_positive)}/{int(r.n)} & {n(r.d_z, 2)} & {e(r.p_holm)}{'$^{*}$' if r.significant else ''} & "
              f"{e(r.reference_p_below_median)} & {SKLEP[consistent]} \\\\\n")
t += "\\multicolumn{10}{l}{\\emph{Medic3 s 160 razredi (pet delitev)}} \\\\\n"
for mod in ('tabpfn', 'tabicl'):
    for arm in ('monotone', 'monotone_noise'):
        r = ref[(ref.model == mod) & (ref.arm == arm)].iloc[0]
        t += f"{IME[mod]} & {ARM[arm]} & {n(r.delta)} & -- & -- & {int(r.n_folds_positive)}/5 & -- & -- & -- & -- \\\\\n"
t += "\\hline\n\\end{tabular}\n\\end{table}\n"
write('tab_uhajanje.tex', t.replace('\\num{-0.0000}', '\\num{0.0000}'))

print('== Test uhajanja ==')
for lab_, q_ in (('34 nenasičenih', LPD[0][0]), ('vseh 64', LPD[2][0])):
    z_ = q_[(q_.model == 'tabpfn') & (q_.arm == 'monotone')]; z_ = z_.control_auc_original - z_.control_auc_arm
    print('kontrola CatBoost, monotona,', lab_, 'izguba na', int((z_ > 1e-9).sum()), 'pridobitev na', int((z_ < -1e-9).sum()),
          'enako', int((z_.abs() <= 1e-9).sum()), 'največja izguba', round(z_.max(), 4), 'največja pridobitev', round(-z_.min(), 4),
          'mediana', f'{z_.median():.1e}', 'IQR', f'{z_.quantile(.75) - z_.quantile(.25):.1e}')
for k_, v_ in LEAD.items(): print('prednost', k_, [round(x, 4) for x in v_], 'izgubljeno', [round(1 - x / v_[0], 3) for x in v_[1:]])
# Zakaj test le na nenasičenih: prednost TabPFN-3.5 pred CatBoostom po nasičenosti (pivot.csv).
for lab, mask in (('nasičene', pv.saturated), ('nenasičene', ~pv.saturated)):
    lead = (pv.tabpfn - pv.catboost)[mask]
    print(f'prednost TabPFN-3.5 pred CatBoost, {lab} ({int(mask.sum())}): povprečje {lead.mean():.4f}, '
          f'največ {lead.max():.4f} ({lead.idxmax()})')
print(open(LK + '/leakage_report.txt', encoding='utf-8').read())
print(open(LKE + '/leakage_saturated_report.txt', encoding='utf-8').read())
print(open(LKE + '/leakage_all_report.txt', encoding='utf-8').read())
print(open(LK + '/leakage_exploratory_report.txt', encoding='utf-8').read())

# 15. Odvisnost prednosti temeljnih modelov od lastnosti množic ------------------------------
# summary/properties_* (scripts/analyze_properties.py, koda 428167b, izhodi 92b1941):
# prednost = max(TabPFN-3.5, TabICL) - max(štirje ansambli), povprečni ROC-AUC.
pa = pd.read_csv(S + '/properties_advantage.csv')
fig, ax = _subplots(figsize=(5.4, 3.0))
for mask, col, mk, lab in ((~pa.saturated, C1, 'o', 'nenasičene'), (pa.saturated, C2, '^', 'nasičene')):
    ax.scatter(pa.n_rows[mask], pa.advantage[mask], s=26, c=col, marker=mk, edgecolors='white', linewidths=0.6,
               label=f'{lab} ({int(mask.sum())})', zorder=3)
ax.set_xscale('log')
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'.replace(',', ' ')))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.2f}'.replace('.', ',')))
ax.axhline(0, color=AXIS, lw=1.0, zorder=1)
ax.axvline(12500, color=MUTED, lw=1.0, ls='--', zorder=1)  # 10 000 učnih primerov
ax.text(12500 * 1.08, 0.068, 'TabPFN v2: do 10 000\nučnih primerov', color=MUTED, fontsize=7.5, va='top')
ax.set_xlabel('število primerov'); ax.set_ylabel('prednost (ROC-AUC)')
ax.set_xlim(350, 2e5)
ax.grid(True, axis='y', which='major', color=GRID, lw=0.5, zorder=0)
for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
ax.legend(frameon=False, loc='upper left', fontsize=8, handletextpad=0.3)
fig.tight_layout()
fig.savefig(os.path.join(SLIKE, 'cc18_prednost.pdf'))
plt.close(fig)
print('== Odvisnost od lastnosti ==')
print(open(S + '/properties_report.txt', encoding='utf-8').read())

# 16. Skladnost z objavljenimi rezultati (poglavje Materiali) ------------------------------
# summary/literature_* (scripts/compare_literature.py): naš povprečni ROC-AUC na 49 množicah
# CC18, ki so tudi v Supplementary Table 4 članka o TabPFN v2 (Hollmann in sod. 2025, zbirka
# TabZilla; results/literature/hollmann2025_tabzilla.csv iz scripts/extract_hollmann2025.py),
# skupno in po domenah (results/datasets/cc18_domains.csv, ročna razvrstitev po izvoru).
lo = pd.read_csv(S + '/literature_overall.csv').set_index('algorithm')
ld = pd.read_csv(S + '/literature_by_domain.csv')
lp = pd.read_csv(S + '/literature_per_dataset.csv')
dom = pd.read_csv(DS + '/cc18_domains.csv')
DOMENE = list(dict.fromkeys(ld.group))  # vrstni red iz compare_literature.py (DOMAINS)
N_L = int(lo.n.iloc[0])
assert N_L == len(lp) and set(lp.dataset) <= set(pv.index) and set(dom.dataset) == set(pv.index)
LIT = [('catboost', 'CatBoost'), ('lightgbm', 'LightGBM'), ('xgboost', 'XGBoost'),
       ('xgboost_tuned', 'XGBoost (uglašeni)'), ('random_forest', 'Naključni gozd'),
       ('tabpfn', 'TabPFN (3.5 / v2)')]
LSRC = [S + '/literature_overall.csv', S + '/literature_by_domain.csv']
LWHAT = ('scripts/compare_literature.py: cc18_boost_lr005/combined in cc18_xgb_tuned proti '
         'results/literature/hollmann2025_tabzilla.csv, domene iz results/datasets/cc18_domains.csv')
t = src(LSRC, what=LWHAT)
t += r"""\begin{table}[htbp]
\centering
\caption{Naši in objavljeni rezultati na """ + str(N_L) + r""" skupnih podatkovnih množicah zbirke OpenML-CC18; objavljeni ansambli~\cite{hollmann2025tabpfn} so uglašeni.}
\label{tab:literatura}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{lrrrrrlr}
\hline
Algoritem & naš & objavljeni & razlika & mediana & $d_z$ & $p_\mathrm{Holm}$ & $r$ \\
\hline
"""
for algo, label in LIT:
    r = lo.loc[algo]
    t += (f"{label} & {n(r.ours_mean)} & {n(r.published_mean)} & {ns(r.diff_mean)} & "
          f"{ns(r.diff_median)} & {ns(r.d_z, 2)} & {e(r.p_holm)}{'$^{*}$' if r.significant else ''} & "
          f"{n(r.pearson, 3)} \\\\\n")
t += "\\hline\n\\end{tabular}\n\\end{table}\n"
write('tab_literatura.tex', t)

t = src(LSRC, what=LWHAT)
t += r"""\begin{table}[H]
\centering
\caption{Povprečna razlika ROC-AUC (naš $-$ objavljeni) po podatkovnih domenah na """ + str(N_L) + r""" skupnih množicah; $n$ je število množic v domeni.}
\label{tab:literatura-domene}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{>{\raggedright\arraybackslash}p{2.5cm}rrrrrrr}
\hline
 & & & & \multicolumn{2}{c}{XGBoost} & Naključni & \\
Domena & $n$ & CatBoost & LightGBM & glavni & uglašeni & gozd & TabPFN \\
\hline
"""
for g in DOMENE + ['Skupaj']:
    sub = (lo if g == 'Skupaj' else ld[ld.group == g].set_index('algorithm'))
    if g == 'Skupaj':
        t += "\\hline\n"
    t += f"{g} & {int(sub.n.iloc[0])} & " + " & ".join(
        ns(sub.loc[a, 'diff_mean']) + ('$^{*}$' if sub.loc[a, 'significant'] else '') for a, _ in LIT) + " \\\\\n"
t += "\\hline\n\\end{tabular}\n\\end{table}\n"
write('tab_literatura_domene.tex', t)

# Priloga: razvrstitev vseh 72 množic v domene; prvi stolpec so množice primerjave.
t = src([DS + '/cc18_domains.csv', S + '/literature_per_dataset.csv'],
        what='ročna razvrstitev po izvoru podatkov iz opisa množice na OpenML; scripts/compare_literature.py')
t += r"""\begin{table}[htbp]
\centering
\caption{Razvrstitev """ + str(N) + r""" podatkovnih množic zbirke OpenML-CC18 v podatkovne domene.}
\label{tab:domene}
\scriptsize
\begin{tabular}{>{\raggedright\arraybackslash}p{2.3cm}>{\raggedright\arraybackslash}p{6.2cm}>{\raggedright\arraybackslash}p{3.9cm}}
\hline
Domena & Množice v primerjavi & Ostale množice \\
\hline
"""
shared = set(lp.dataset)
for g in DOMENE:
    names = sorted(dom.loc[dom.domain == g, 'dataset'], key=str.lower)
    inn = [ime(x) for x in names if x in shared]; out = [ime(x) for x in names if x not in shared]
    t += f"{g} ({len(inn)} + {len(out)}) & {', '.join(inn)} & {', '.join(out) or '--'} \\\\\n"
t += "\\hline\n\\end{tabular}\n\\end{table}\n"
write('tab_domene.tex', t)
assert set(dom.domain) == set(DOMENE)

print('== Skladnost z objavljenimi rezultati ==')
print(open(S + '/literature_report.txt', encoding='utf-8').read())
