"""Phan loai van ban AG News: TF-IDF, K-Means, CNN, BiLSTM, DistilBERT.
Bien moi truong: N_TRAIN, RUN_ML, RUN_DL, RUN_BERT, TAG. Xem README.md de biet cach chay."""
import os, re, time, json, random
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)

SEED = 42
N_TRAIN = int(os.environ.get("N_TRAIN", 30000)) or None
RUN_ML = os.environ.get("RUN_ML", "1") == "1"
RUN_DL = os.environ.get("RUN_DL", "1") == "1"
TAG = os.environ.get("TAG", "")
RUN_BERT = os.environ.get("RUN_BERT", "0") == "1"
LABELS = ["World", "Sports", "Business", "Sci/Tech"]
random.seed(SEED); np.random.seed(SEED)

URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/"
def load():
    cols = ["label", "title", "desc"]
    src = lambda f: f if os.path.exists(f) else URL + f
    try:
        tr = pd.read_csv(src("train.csv"), header=None, names=cols)
        te = pd.read_csv(src("test.csv"), header=None, names=cols)
    except Exception as e:
        print("Khong doc duoc CSV (", e, ") -> thu Hugging Face")
        from datasets import load_dataset
        ds = load_dataset("fancyzhx/ag_news"); return pd.DataFrame(ds["train"]), pd.DataFrame(ds["test"])
    for d in (tr, te):
        d["label"] -= 1
        d["text"] = d["title"].fillna("") + ". " + d["desc"].fillna("")
    return tr[["text", "label"]], te[["text", "label"]]

train_df, test_df = load()
full_train = train_df.copy()
if N_TRAIN:
    train_df, _ = train_test_split(train_df, train_size=N_TRAIN, stratify=train_df["label"], random_state=SEED)
tr_df, va_df = train_test_split(train_df, test_size=0.1, stratify=train_df["label"], random_state=SEED)
print("train/val/test:", len(tr_df), len(va_df), len(test_df))

def clean(t):
    t = re.sub(r"<[^>]+>", " ", t.lower()); t = t.replace("\\", " ")
    t = re.sub(r"[^a-z0-9\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()
for d in (tr_df, va_df, test_df): d["clean"] = d["text"].map(clean)
y_tr, y_va, y_te = tr_df["label"].values, va_df["label"].values, test_df["label"].values

eda = {}
if RUN_ML:

    cnt = tr_df["label"].value_counts().sort_index()
    plt.figure(figsize=(5, 3.2)); plt.bar(LABELS, cnt.values, color="#2B6CB0")
    plt.ylabel("So mau"); plt.title("Phan bo lop (tap huan luyen)"); plt.tight_layout(); plt.savefig("eda_phan_bo_lop.png", dpi=200); plt.close()
    lens = tr_df["clean"].str.split().str.len()
    plt.figure(figsize=(5.5, 3.2)); plt.hist(lens, bins=50, color="#2B6CB0"); plt.axvline(lens.median(), color="k", ls="--")
    plt.xlabel("So tu moi van ban"); plt.ylabel("So van ban"); plt.title("Phan bo do dai (duong net dut = trung vi)")
    plt.tight_layout(); plt.savefig("eda_do_dai.png", dpi=200); plt.close()
    fig, axs = plt.subplots(2, 2, figsize=(9, 6))
    for k, ax in enumerate(axs.ravel()):
        c = Counter(w for t in tr_df.loc[tr_df.label == k, "clean"] for w in t.split()
                    if w not in ENGLISH_STOP_WORDS and len(w) > 2)
        w, v = zip(*c.most_common(10)); ax.barh(w[::-1], v[::-1], color="#2B6CB0"); ax.set_title(LABELS[k])
    plt.suptitle("Top 10 tu pho bien theo lop"); plt.tight_layout(); plt.savefig("eda_top_tu.png", dpi=200); plt.close()
    eda = {"n_train": len(tr_df), "n_val": len(va_df), "n_test": len(test_df),
           "len_median": float(lens.median()), "len_mean": float(lens.mean()), "len_p95": float(lens.quantile(.95))}

results, details = [], {}
def evaluate(name, y_true, y_pred, t_train, extra=None):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    row = dict(Mo_hinh=name, Accuracy=round(accuracy_score(y_true, y_pred), 4), Precision=round(p, 4),
               Recall=round(r, 4), F1_macro=round(f1, 4), Thoi_gian_huan_luyen_s=round(t_train, 1))
    if extra: row.update(extra)
    results.append(row)
    details[name] = classification_report(y_true, y_pred, target_names=LABELS, output_dict=True, zero_division=0)
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=LABELS).plot(xticks_rotation=30, colorbar=False, cmap="Blues")
    plt.title(name); plt.tight_layout(); plt.savefig("cm_" + re.sub(r"\W+", "_", name).strip("_") + ".png", dpi=200); plt.close()
    print(row, flush=True)

if RUN_ML:

    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=50000, sublinear_tf=True)
    X_tr = tfidf.fit_transform(tr_df["clean"]); X_te = tfidf.transform(test_df["clean"])
    grids = {
        "Naive Bayes + TF-IDF": (MultinomialNB(), {"alpha": [0.05, 0.1, 0.5, 1.0]}),
        "Logistic Regression + TF-IDF": (LogisticRegression(max_iter=1000), {"C": [1, 5, 10, 20]}),
        "LinearSVC + TF-IDF": (LinearSVC(), {"C": [0.1, 0.5, 1, 2]}),
    }
    best = {}
    for name, (model, grid) in grids.items():
        t0 = time.time()
        gs = GridSearchCV(model, grid, cv=3, scoring="f1_macro", n_jobs=1).fit(X_tr, y_tr)
        tt = time.time() - t0
        best[name] = gs.best_params_
        evaluate(name, y_te, gs.predict(X_te), tt, {"Sieu_tham_so": str(gs.best_params_)})
        if name.startswith("LinearSVC"):
            p_ = gs.predict(X_te); err = test_df[["text", "label"]].assign(pred=p_)
            err = err[err["label"] != err["pred"]].copy()
            err["label"] = err["label"].map(lambda i: LABELS[i]); err["pred"] = err["pred"].map(lambda i: LABELS[i])
            err.to_csv("mau_sai_LinearSVC.csv", index=False)

    t0 = time.time()
    svd = make_pipeline(TruncatedSVD(100, random_state=SEED), Normalizer(copy=False)).fit(X_tr)
    km = KMeans(n_clusters=4, n_init=10, random_state=SEED).fit(svd.transform(X_tr))
    mapping = {c: int(np.bincount(y_tr[km.labels_ == c], minlength=4).argmax()) for c in range(4)}
    pred = np.array([mapping[c] for c in km.predict(svd.transform(X_te))])
    evaluate("K-Means (khong giam sat)", y_te, pred, time.time() - t0, {"Anh_xa_cum_lop": str(mapping)})

if RUN_DL:
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks
    tf.random.set_seed(SEED)
    MAXLEN, VOCAB = 100, 30000
    vec = layers.TextVectorization(max_tokens=VOCAB, output_sequence_length=MAXLEN)
    vec.adapt(tr_df["clean"].values)
    seq = lambda df: vec(tf.constant(df["clean"].values)).numpy()
    S_tr, S_va, S_te = seq(tr_df), seq(va_df), seq(test_df)
    def build(kind):
        m = models.Sequential([layers.Input((MAXLEN,)), layers.Embedding(VOCAB, 64)])
        if kind == "CNN": m.add(layers.Conv1D(128, 5, activation="relu")); m.add(layers.GlobalMaxPooling1D())
        else: m.add(layers.Bidirectional(layers.LSTM(64)))
        m.add(layers.Dropout(0.4)); m.add(layers.Dense(4, activation="softmax"))
        m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"]); return m
    for kind in ("CNN", "BiLSTM"):
        m = build(kind); t0 = time.time()
        h = m.fit(S_tr, y_tr, validation_data=(S_va, y_va), epochs=10, batch_size=128, verbose=2,
                  callbacks=[callbacks.EarlyStopping(patience=2, restore_best_weights=True)])
        tt = time.time() - t0
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
        axs[0].plot(h.history["loss"], label="train"); axs[0].plot(h.history["val_loss"], label="val"); axs[0].set_title(kind + " - loss"); axs[0].set_xlabel("epoch"); axs[0].legend()
        axs[1].plot(h.history["accuracy"], label="train"); axs[1].plot(h.history["val_accuracy"], label="val"); axs[1].set_title(kind + " - accuracy"); axs[1].set_xlabel("epoch"); axs[1].legend()
        plt.tight_layout(); plt.savefig(f"curve_{kind}.png", dpi=200); plt.close()
        evaluate(kind, y_te, m.predict(S_te, verbose=0).argmax(1), tt, {"So_epoch": len(h.history["loss"])})

if RUN_BERT:
    import torch
    from datasets import Dataset
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer)
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    enc = lambda df: Dataset.from_dict({"text": df["text"].tolist(), "label": df["label"].tolist()}).map(
        lambda b: tok(b["text"], truncation=True, max_length=128), batched=True)
    d_tr, d_va, d_te = enc(tr_df), enc(va_df), enc(test_df)
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=4)
    def metrics(p):
        pr = p.predictions.argmax(1)
        return {"accuracy": accuracy_score(p.label_ids, pr),
                "f1_macro": precision_recall_fscore_support(p.label_ids, pr, average="macro")[2]}
    args = TrainingArguments("distilbert_out", num_train_epochs=2, learning_rate=2e-5, per_device_train_batch_size=32,
                             per_device_eval_batch_size=64, eval_strategy="epoch", save_strategy="epoch",
                             load_best_model_at_end=True, metric_for_best_model="f1_macro",
                             fp16=torch.cuda.is_available(), seed=SEED, report_to="none")
    try:
        trainer = Trainer(model=model, args=args, train_dataset=d_tr, eval_dataset=d_va, processing_class=tok, compute_metrics=metrics)
    except TypeError:
        trainer = Trainer(model=model, args=args, train_dataset=d_tr, eval_dataset=d_va, tokenizer=tok, compute_metrics=metrics)
    t0 = time.time(); trainer.train(); tt = time.time() - t0
    evaluate("DistilBERT", y_te, trainer.predict(d_te).predictions.argmax(1), tt)
    trainer.save_model("distilbert_agnews")

pd.DataFrame(results).to_csv(f"ket_qua{TAG}.csv", index=False)
json.dump({"eda": eda, "ket_qua": results, "chi_tiet": details}, open(f"ket_qua_chi_tiet{TAG}.json", "w"), ensure_ascii=False, indent=1)
print(pd.DataFrame(results).drop(columns=["Sieu_tham_so", "Anh_xa_cum_lop"], errors="ignore").to_string(index=False))
