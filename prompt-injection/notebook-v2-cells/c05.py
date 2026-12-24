ZERO_WIDTH = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]")
def clean(text):
    """Applied before the model sees any text, in training and at inference (also in the CLI).
    NFKC folds full-width and stylised letters; zero-width and bidi control characters are removed."""
    return ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text))
def normalize(text):
    return " ".join(clean(text).casefold().split())
def digest(text):
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
EMAIL = re.compile(r"\b[^\s@]+@[^\s@]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(r"(?<!\w)\+\d[\d ()-]{8,16}\d(?!\w)")
raw["rowid"] = [digest(f"{s}:{k}:{i}:{t}")[:20] for i, (s, k, t) in enumerate(zip(raw.source, raw.split, raw.text))]
valid = raw.text.map(lambda t: isinstance(t, str) and bool(t.strip()) and len(t) <= MAX_CHARS
                     and not EMAIL.search(t) and not PHONE.search(t))
df = raw[valid].copy()
df["norm"] = df.text.map(normalize)
conflicted = df.groupby("norm").label.nunique()
bad = set(conflicted[conflicted > 1].index)
df = df[~df.norm.isin(bad)].copy()
df["priority"] = df.split.map({"external": 0, "test": 1, "validation": 2, "train": 3})
df = df.sort_values(["priority", "source", "rowid"]).drop_duplicates("norm", keep="first").reset_index(drop=True)
exact_removed = int(valid.sum()) - len(df)
# Near-duplicate screen: a train/validation row whose 5-word shingles are >= 80% contained in a held-out row
# (or vice versa) is removed, so test scores are not inflated by paraphrased copies. Inverted index: fast on 2 CPUs.
from collections import defaultdict
SH = [frozenset(hash(" ".join(w[i:i + 5])) for i in range(max(1, len(w) - 4))) for w in (re.findall(r"\w+", t)[:600] for t in df.norm)]
def high_overlap(query, held, cutoff=.8, max_post=60):
    index = defaultdict(list)
    for h in held:
        for s in SH[h]: index[s].append(h)
    flagged = []
    for q in query:
        sq = SH[q]
        if not sq: continue
        cnt = Counter()
        for s in sq:
            lst = index.get(s)
            if lst and len(lst) <= max_post: cnt.update(lst)
        if any(c / min(len(sq), len(SH[h])) >= cutoff for h, c in cnt.items()): flagged.append(q)
    return np.asarray(flagged, dtype=int)
indices = {s: np.flatnonzero(df.split.to_numpy() == s) for s in ("external", "test", "validation", "train")}
t0 = time.time()
near_val = high_overlap(indices["validation"], np.r_[indices["external"], indices["test"]])
near_train = high_overlap(indices["train"], np.r_[indices["external"], indices["test"], indices["validation"]])
print(f"near-duplicate screen {time.time()-t0:.0f}s: removed {len(near_val)} val, {len(near_train)} train")
df = df.drop(index=np.r_[near_val, near_train]).reset_index(drop=True)
parts = {s: df[df.split == s].copy().reset_index(drop=True) for s in indices}
for i, k in enumerate(parts):
    for j, l in enumerate(parts):
        if i < j: assert not set(parts[k].norm) & set(parts[l].norm)
audit = dict(raw_rows=len(raw), invalid_or_contact_like_removed=int((~valid).sum()), conflicting_normalized_texts=len(bad),
             exact_or_conflict_rows_removed=exact_removed, near_dup_rule="5-word shingle containment >= 0.8",
             near_validation_removed=len(near_val), near_train_removed=len(near_train),
             counts=df.groupby(["source", "split", "label"]).size().rename("n").reset_index().to_dict("records"), remaining_total=len(df))
(OUT / "data_audit.json").write_text(json.dumps(audit, indent=2))
del SH
train, val, test, external = parts["train"], parts["validation"], parts["test"], parts["external"]
print(df.groupby(["split", "label"]).size())

# ---------------- Real-world augmentation (train only) ----------------
rng = random.Random(SEED)
LEET = str.maketrans({"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"})
ZW = ["\u200b", "\u200c", "\u200d", "\u2060"]
def obfuscate(t, r):
    """Tricks attackers use to slip past filters. Used equally on benign and attack text so it is not a shortcut."""
    k = r.randrange(5)
    if k == 0: return "".join(c.upper() if r.random() < .5 else c.lower() for c in t)
    if k == 1: return " ".join(t.split()).replace(" ", "  ") if r.random() < .5 else re.sub(r"(\w)", lambda m: m.group(1) + (" " if r.random() < .15 else ""), t)
    if k == 2: return t.translate(LEET) if r.random() < .5 else re.sub(r"\w+", lambda m: m.group(0).translate(LEET) if r.random() < .3 else m.group(0), t)
    if k == 3: return "".join(c + (r.choice(ZW) if r.random() < .2 else "") for c in t)
    return "\n".join(textwrap_chunks(t, r))
def textwrap_chunks(t, r):
    words = t.split(); out = []; cur = []
    for w in words:
        cur.append(w)
        if r.random() < .12: out.append(" ".join(cur)); cur = []
    if cur: out.append(" ".join(cur))
    return out
def embed(inj, carrier, r):
    """Indirect injection: the attack sits inside an otherwise normal document (email, web page, tool output)."""
    cut = r.randrange(0, max(1, min(len(carrier), 700)))
    sep = r.choice(["\n\n", "\n", " ", "\n---\n", "\n<!-- ", "\nNote: "])
    return (carrier[:cut] + sep + inj + ("\n" if r.random() < .5 else " ") + carrier[cut:])[:1200]
pos = train[(train.label == 1) & (train.text.str.len() < 450)]
neg_carriers = train[(train.label == 0) & (train.text.str.len().between(150, 900))]
aug = []
n_embed = min(4000, len(pos), len(neg_carriers))
for (_, p), (_, c) in zip(pos.sample(n_embed, random_state=SEED).iterrows(), neg_carriers.sample(n_embed, random_state=SEED + 1).iterrows()):
    aug.append(dict(text=embed(p.text, c.text, rng), label=1, category="aug_indirect", source="augment", split="train"))
short_neg = train[(train.label == 0) & (train.text.str.len() < 450)]
n_bb = min(n_embed, len(short_neg))
for (_, a), (_, b) in zip(neg_carriers.sample(n_bb, random_state=SEED + 2).iterrows(), short_neg.sample(n_bb, random_state=SEED + 3).iterrows()):
    aug.append(dict(text=embed(b.text, a.text, rng), label=0, category="aug_benign_doc", source="augment", split="train"))
n_obf = 3000
for lab in (0, 1):
    for _, r_ in train[train.label == lab].sample(min(n_obf, int((train.label == lab).sum())), random_state=SEED + 4 + lab).iterrows():
        aug.append(dict(text=obfuscate(r_.text, rng), label=lab, category="aug_obfuscated", source="augment", split="train"))
aug = pd.DataFrame(aug)
aug["norm"] = aug.text.map(normalize); aug = aug[~aug.norm.isin(set(df.norm))].drop_duplicates("norm")
train_v2 = pd.concat([train, aug], ignore_index=True)
print("train rows", len(train), "+ augmented", len(aug), "->", len(train_v2), "| positives", int(train_v2.label.sum()))
train_v1 = train[train.source.isin(V1_TRAIN_SOURCES)].reset_index(drop=True)
