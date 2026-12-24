baseline = Pipeline([("features", FeatureUnion([
    ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=80000, sublinear_tf=True)),
    ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=80000, sublinear_tf=True)),
])), ("classifier", LogisticRegression(max_iter=600, class_weight="balanced", random_state=SEED))])
t0 = time.monotonic()
baseline.fit(train_v2.text.map(clean), train_v2.label)
base_fit_seconds = time.monotonic() - t0
print(f"TF-IDF baseline fitted in {base_fit_seconds:.0f}s")
