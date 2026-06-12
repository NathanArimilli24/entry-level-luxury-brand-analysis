"""
Edmunds Entry-Level Luxury forum — competitive text-mining analysis (Tasks A-H).
Reproducible pipeline. Reads edmunds_forum_posts.csv (userid, date, message).
"""
import os, re, json, math
import numpy as np
import pandas as pd
from collections import Counter
from itertools import combinations
from scipy.stats import linregress, t
from sklearn.manifold import MDS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords

DATA = os.environ.get("EDM_DATA", os.path.join(os.path.dirname(__file__), "..", "data", "edmunds_forum_posts.csv"))
OUT  = os.environ.get("EDM_OUT", os.path.join(os.path.dirname(__file__), "..", "output"))
os.makedirs(OUT, exist_ok=True)
SEED = 42
STOP = set(stopwords.words("english"))
WORD = re.compile(r"[a-z0-9][a-z0-9'\-]*")

# ----------------------------------------------------------------------------
# Brand map (era-appropriate, 2002-2007 entry-level luxury). Names/aliases +
# UNAMBIGUOUS model codes (digit-bearing codes can't collide with English words).
# ----------------------------------------------------------------------------
BRANDS = {
 "BMW": ["bmw","bimmer","beemer","bimmers","bmws","325i","328i","330i","330ci","330xi",
         "323i","335i","325ci","328ci","318i","320i","530i","540i","545i","525i","535i",
         "550i","m3","m5","e46","e90","e92","e39","e36","e30","e60"],
 "Acura": ["acura","acuras","tl","tsx","rsx","integra","mdx","rl","cl","vigor"],
 "Infiniti": ["infiniti","infinity","g35","g35x","g35s","g37","g20","i30","i35","m45","m35","q45","fx35","fx45"],
 "Lexus": ["lexus","is300","is250","is350","es300","es330","es350","gs300","gs350","gs400","gs430",
           "sc430","ls430","rx300","rx330"],
 "Cadillac": ["cadillac","caddy","cts","sts","cts-v"],
 "Audi": ["audi","audis","a4","a6","a8","s4","s6","tt","quattro"],
 "Mercedes-Benz": ["mercedes","benz","merc","mercedes-benz","mercedesbenz","c230","c240","c280",
                   "c320","c350","c55","c43","e320","e500","e55","e430","clk","slk"],
 "Honda": ["honda","hondas","accord","civic"],
 "Volvo": ["volvo","volvos","s40","s60","s80","s60r","v70","xc90","xc70"],
 "Toyota": ["toyota","toyotas","camry","corolla","avalon"],
 "Nissan": ["nissan","nissans","altima","maxima","sentra"],
 "Volkswagen": ["volkswagen","vw","vws","passat","jetta","gti"],
 "Saab": ["saab","saabs"],
 "Subaru": ["subaru","subarus","wrx","impreza","legacy"],
 "Jaguar": ["jaguar","jag","jags"],
 "Mazda": ["mazda","mazdas","mazda3","mazda6","miata"],
 "Hyundai": ["hyundai","hyundais","sonata","elantra","tiburon"],
 "Mitsubishi": ["mitsubishi","lancer"],
 "Chrysler": ["chrysler","chryslers","300m"],
 "Ford": ["ford","fords","mustang","taurus"],
}
TOK2BRAND = {}
for b, toks in BRANDS.items():
    for tkn in toks:
        TOK2BRAND.setdefault(tkn, b)

# ----------------------------------------------------------------------------
# Load + light clean
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA).dropna(subset=["message"])
df = df[df["message"].astype(str).str.strip().ne("")].copy()
N = len(df)
print(f"[data] {N} non-empty posts loaded from {DATA}")

msg_lower = df["message"].astype(str).str.lower().tolist()
msg_tokens = [WORD.findall(m) for m in msg_lower]          # tokens per message (with stopwords)
msg_tokset = [set(t) for t in msg_tokens]

def brands_in(tokset):
    return {TOK2BRAND[t] for t in tokset if t in TOK2BRAND}

msg_brands = [brands_in(s) for s in msg_tokset]            # set of brands per message

# ============================================================================
# TASK A — Zipf's law (raw words, keep stopwords, no stemming/lemmatization)
# ============================================================================
all_tokens = [t for toks in msg_tokens for t in toks]
freq = Counter(all_tokens)
ranked = sorted(freq.items(), key=lambda x: x[1], reverse=True)
za = pd.DataFrame(ranked, columns=["word","count"])
za["rank"] = np.arange(1, len(za)+1)
za["p"] = za["count"]/za["count"].sum()
za["log_rank"] = np.log(za["rank"]); za["log_p"] = np.log(za["p"])
res = linregress(za["log_rank"], za["log_p"])
s_hat = -res.slope
dof = len(za)-2
tstat = (res.slope-(-1))/res.stderr
pval = 2*t.sf(abs(tstat), dof)
crit = t.ppf(0.975, dof)
ci = (-(res.slope+crit*res.stderr), -(res.slope-crit*res.stderr))
zipf_stats = dict(total_tokens=len(all_tokens), unique_tokens=len(za),
                  slope=res.slope, s_hat=s_hat, r2=res.rvalue**2,
                  intercept=res.intercept, t_stat=tstat, p_value=pval, ci_low=ci[0], ci_high=ci[1])
print("\n[Task A] Zipf:", {k:(round(v,4) if isinstance(v,float) else v) for k,v in zipf_stats.items()})

# top-100 empirical vs theoretical 1/rank
top = za.head(100).copy()
top["zipf_theory"] = top["p"].iloc[0]/top["rank"]
plt.figure(figsize=(8,6))
plt.loglog(top["rank"], top["p"], "o", ms=5, label="Empirical (top 100 words)")
plt.loglog(top["rank"], top["zipf_theory"], "-", label="Zipf theory (s=1)")
plt.xlabel("Rank (log)"); plt.ylabel("Relative frequency (log)")
plt.title("Task A — Zipf's Law: Empirical vs Theory (top 100 words)")
plt.legend(); plt.tight_layout(); plt.savefig(f"{OUT}/taskA_zipf_top100.png", dpi=150); plt.close()
# full OLS fit
plt.figure(figsize=(8,6))
plt.scatter(za["log_rank"], za["log_p"], s=4, alpha=0.25, label="All words")
xs=za["log_rank"].values
plt.plot(xs, res.intercept+res.slope*xs, "r-",
         label=f"OLS: log p = {res.intercept:.2f} {res.slope:.2f}·log rank  (R²={res.rvalue**2:.3f})")
plt.xlabel("log(rank)"); plt.ylabel("log(relative frequency)")
plt.title("Task A — Zipf's Law OLS fit (all words)")
plt.legend(); plt.tight_layout(); plt.savefig(f"{OUT}/taskA_zipf_ols.png", dpi=150); plt.close()
za.head(2000).to_csv(f"{OUT}/all_words_frequency.csv", index=False)

# ============================================================================
# TASK B — Top brands by frequency (one count per message)
# ============================================================================
brand_counts = Counter()
for bs in msg_brands:
    brand_counts.update(bs)
brand_df = pd.DataFrame(brand_counts.most_common(), columns=["brand","messages"])
brand_df["pct_of_posts"] = (100*brand_df["messages"]/N).round(1)
brand_df.to_csv(f"{OUT}/brand_frequency.csv", index=False)
TOP10 = brand_df["brand"].head(10).tolist()
print("\n[Task B] Top 10 brands:")
print(brand_df.head(10).to_string(index=False))

# ============================================================================
# TASK C — Lift ratios between top-10 brands
# ============================================================================
n_b = {b: sum(1 for bs in msg_brands if b in bs) for b in TOP10}
def lift(a,b):
    nab = sum(1 for bs in msg_brands if a in bs and b in bs)
    if n_b[a]==0 or n_b[b]==0 or nab==0: return np.nan
    return N*nab/(n_b[a]*n_b[b])
liftM = pd.DataFrame(index=TOP10, columns=TOP10, dtype=float)
for a in TOP10:
    for b in TOP10:
        liftM.loc[a,b] = 1.0 if a==b else lift(a,b)
liftM.to_csv(f"{OUT}/brand_lift_matrix.csv")
pairs = [(a,b,liftM.loc[a,b]) for a,b in combinations(TOP10,2)]
pairs_df = pd.DataFrame(pairs, columns=["brand_1","brand_2","lift"]).sort_values("lift", ascending=False)
pairs_df.to_csv(f"{OUT}/brand_lift_pairs.csv", index=False)
print("\n[Task C] Top & bottom brand-pair lifts:")
print(pairs_df.head(6).to_string(index=False)); print("..."); print(pairs_df.tail(4).to_string(index=False))

# ============================================================================
# TASK D — MDS map from lift (dissimilarity = 1/lift)
# ============================================================================
# dissimilarity = 1/lift: high co-occurrence -> small distance. 1/lift also
# naturally compresses the extreme high-lift mainstream cluster (the guideline's
# hint to "manipulate extreme lift values") and gives the lowest 2-D stress.
diss = 1.0/liftM.values.astype(float)
np.fill_diagonal(diss, 0.0)
diss = (diss+diss.T)/2
mds = MDS(n_components=2, dissimilarity="precomputed", random_state=SEED, n_init=12, max_iter=800, normalized_stress="auto")
coords = mds.fit_transform(diss)
# Kruskal stress-1 (interpretable 0-1 fit): sqrt(sum (d-dhat)^2 / sum d^2) over off-diagonal
iu = np.triu_indices(len(TOP10), 1)
dhat = np.sqrt(((coords[:,None,:]-coords[None,:,:])**2).sum(-1))[iu]
dij = diss[iu]
stress1 = math.sqrt(((dij-dhat)**2).sum()/ (dij**2).sum())
plt.figure(figsize=(8,7))
plt.scatter(coords[:,0], coords[:,1], s=70, c="steelblue", zorder=3)
for i,b in enumerate(TOP10):
    plt.annotate(b, (coords[i,0], coords[i,1]), xytext=(6,4), textcoords="offset points", fontsize=11)
plt.title("Task D — MDS brand map (proximity = high co-occurrence / lift)")
plt.xlabel("MDS dimension 1"); plt.ylabel("MDS dimension 2"); plt.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(f"{OUT}/taskD_mds_map.png", dpi=150); plt.close()
pd.DataFrame({"brand":TOP10,"x":coords[:,0],"y":coords[:,1]}).to_csv(f"{OUT}/mds_coords.csv", index=False)
print(f"\n[Task D] MDS Kruskal stress-1 = {stress1:.4f}")

# ============================================================================
# TASK F — Top-5 attributes + attribute x brand lift
# ============================================================================
ATTR = {
 "Performance": ["performance","handling","power","powerful","acceleration","accelerate","fast","speed",
                 "hp","horsepower","torque","quick","agile","sporty","sport","fun","nimble","brakes","braking"],
 "Price/Value": ["price","priced","pricing","cost","costs","value","expensive","cheap","cheaper","money",
                 "afford","affordable","worth","deal","msrp","payment","lease","resale","bargain"],
 "Luxury": ["luxury","luxurious","premium","upscale","prestige","prestigious","refined","elegant","classy","plush"],
 "Comfort": ["comfort","comfortable","ride","quiet","seats","seat","smooth","spacious","roomy","room","legroom"],
 "Reliability": ["reliability","reliable","dependable","quality","durable","build","reliablity"],
 "Styling": ["styling","style","looks","design","exterior","interior","sleek","sexy","beautiful","gorgeous","ugly"],
 "Safety": ["safety","safe","airbag","airbags","crash","abs","stability","traction"],
 "Technology": ["technology","tech","navigation","gps","ipod","bluetooth","gadgets","electronics"],
}
attr_present = {}
attr_counts = {}
for a, kws in ATTR.items():
    kset = set(kws)
    present = [bool(s & kset) for s in msg_tokset]
    attr_present[a] = present
    attr_counts[a] = sum(present)
attr_df = pd.DataFrame(sorted(attr_counts.items(), key=lambda x:-x[1]), columns=["attribute","messages"])
attr_df["pct_of_posts"] = (100*attr_df["messages"]/N).round(1)
attr_df.to_csv(f"{OUT}/attribute_frequency.csv", index=False)
TOP5_ATTR = attr_df["attribute"].head(5).tolist()
print("\n[Task F] Attribute frequency:"); print(attr_df.to_string(index=False))

# attribute x brand lift. Restrict to the 5 core luxury brands by volume so the
# associations are statistically robust (low-volume brands give noisy lifts).
CORE5 = TOP10[:5]
def lift_attr_brand(a_present, brand):
    na = sum(a_present); nb = n_b[brand]
    nab = sum(1 for i in range(N) if a_present[i] and brand in msg_brands[i])
    if na==0 or nb==0 or nab==0: return np.nan
    return N*nab/(na*nb)
ab = pd.DataFrame(index=TOP5_ATTR, columns=CORE5, dtype=float)
for a in TOP5_ATTR:
    for b in CORE5:
        ab.loc[a,b] = round(lift_attr_brand(attr_present[a], b), 3)
ab.to_csv(f"{OUT}/attribute_brand_lift.csv")
print(f"\n[Task F] Attribute x brand lift (top-5 attributes x core-5 brands {CORE5}):")
print(ab.to_string())
print("\n[Task F] Strongest core brand per attribute:")
for a in TOP5_ATTR:
    b = ab.loc[a].astype(float).idxmax()
    print(f"   {a:12s} -> {b} (lift {ab.loc[a,b]})")

# ============================================================================
# TASK H — Most aspirational brand (lift of desire/want-to-own language x brand)
# ============================================================================
# Ownership-desire lexicon: language about WANTING TO OWN/BUY (not generic praise).
ASPIRE = {"want","wanted","wants","dream","dreams","dreamed","wish","wished","aspire","aspirational",
          "aspiration","desire","desired","desirable","lust","lusting","drool","drooling","crave",
          "craving","covet","someday","yearn"}
asp_present = [bool(s & ASPIRE) for s in msg_tokset]
n_asp = sum(asp_present)
asp_rows = []
for b in TOP10:
    nb = n_b[b]
    nab = sum(1 for i in range(N) if asp_present[i] and b in msg_brands[i])
    lift_b = N*nab/(n_asp*nb) if (n_asp and nb and nab) else np.nan
    share = 100*nab/nb if nb else np.nan
    asp_rows.append((b, nb, nab, round(share,1), round(lift_b,3)))
asp_df = pd.DataFrame(asp_rows, columns=["brand","brand_msgs","with_aspiration","pct_aspirational","aspiration_lift"]).sort_values("aspiration_lift", ascending=False)
asp_df.to_csv(f"{OUT}/aspiration_lift.csv", index=False)
base = 100*n_asp/N
print(f"\n[Task H] Aspiration base rate = {base:.1f}% of posts ({n_asp} posts).")
print(asp_df.to_string(index=False))

# ---- dump machine-readable summary ----
summary = dict(N=N, zipf=zipf_stats, top10=TOP10,
               brand_freq=brand_df.head(12).to_dict("records"),
               top_pairs=pairs_df.head(8).to_dict("records"),
               bottom_pairs=pairs_df.tail(4).to_dict("records"),
               mds_stress=stress1, attributes=attr_df.to_dict("records"),
               attr_brand_strongest={a: ab.loc[a].astype(float).idxmax() for a in TOP5_ATTR},
               aspiration_base=base, aspiration=asp_df.to_dict("records"))
with open(f"{OUT}/summary.json","w") as f:
    json.dump(summary, f, indent=2, default=str)
print(f"\n[done] outputs in {OUT}")
