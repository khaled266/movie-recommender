import pandas as pd
import numpy as np
from surprise import SVD, Dataset, Reader
from surprise.model_selection import cross_validate
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from hybrid_recommender.preprocessing import load_and_preprocess
from hybrid_recommender.collaborative import CollaborativeFilteringRecommender
from hybrid_recommender.content_based import ContentBasedRecommender
from hybrid_recommender.hybrid import HybridRecommender


# ══════════════════════════════════════════════════════════════════════════════
#  PRECISION / RECALL / F1 @ K
# ══════════════════════════════════════════════════════════════════════════════

def precision_recall_at_k(predict_fn_or_cf, testset: pd.DataFrame,
                           k: int = 10, threshold: float = 3.5):
    """
    Generic Precision@K / Recall@K / F1@K.

    Parameters
    ----------
    predict_fn_or_cf : callable(user_id, movie_id) -> float
        Either a plain predict function OR a CF recommender object
        that has a .predict(user_id, movie_id) method.
        (Accepts both for backward compatibility with app.py)
    testset    : pd.DataFrame  with columns [userId, movieId, rating]
    k          : int  — cutoff
    threshold  : float — minimum rating to count as 'relevant'
    """
    # Backward-compatible: accept CF object or plain function
    predict_fn = (predict_fn_or_cf.predict
                  if hasattr(predict_fn_or_cf, "predict")
                  else predict_fn_or_cf)
    precisions, recalls = [], []

    for uid, group in testset.groupby("userId"):
        relevant = set(group[group["rating"] >= threshold]["movieId"])
        if not relevant:
            continue

        group = group.copy()
        group["pred"] = group["movieId"].apply(lambda m: predict_fn(uid, m))  # noqa
        top_k = set(group.nlargest(k, "pred")["movieId"])

        n_hit = len(top_k & relevant)
        precisions.append(n_hit / k)
        recalls.append(n_hit / len(relevant))

    prec = float(np.mean(precisions))
    rec  = float(np.mean(recalls))
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


# ══════════════════════════════════════════════════════════════════════════════
#  CONTENT-BASED EVALUATION  (ranking-only — no rating prediction)
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_content_based(cb: ContentBasedRecommender,
                            ratings: pd.DataFrame,
                            testset: pd.DataFrame,
                            k: int = 10,
                            threshold: float = 3.5):
    """
    Evaluate the CB model using Precision@K / Recall@K / F1@K.

    CB has no rating-scale prediction, so we use cosine similarity
    as a proxy score (average similarity to the user's liked training movies).
    RMSE / MAE are not applicable for pure CB, so we return None for them.
    """
    id_to_idx = pd.Series(
        cb.movies.index, index=cb.movies["movieId"]
    ).drop_duplicates()

    train_ratings = ratings[~ratings.index.isin(testset.index)]

    def cb_predict(uid, mid):
        liked = list(
            train_ratings[
                (train_ratings["userId"] == uid) &
                (train_ratings["rating"] >= threshold)
            ]["movieId"]
        )
        if not liked or mid not in id_to_idx.index:
            return 0.0
        liked_in_model = [m for m in liked if m in id_to_idx.index]
        if not liked_in_model:
            return 0.0
        cand_idx  = id_to_idx[mid]
        liked_idx = [id_to_idx[m] for m in liked_in_model]
        return float(cb.cosine_sim[cand_idx, liked_idx].mean())

    prec, rec, f1 = precision_recall_at_k(cb_predict, testset, k=k,
                                           threshold=threshold)
    print(f"[Content-Based]  Precision@{k}={prec:.4f}  "
          f"Recall@{k}={rec:.4f}  F1@{k}={f1:.4f}  "
          f"(RMSE/MAE: N/A — no rating-scale output)")
    return {"RMSE": None, "MAE": None,
            f"Precision@{k}": prec, f"Recall@{k}": rec, f"F1@{k}": f1}


# ══════════════════════════════════════════════════════════════════════════════
#  COLLABORATIVE FILTERING EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_collaborative(cf: CollaborativeFilteringRecommender,
                            k: int = 10, threshold: float = 3.5):
    """RMSE, MAE, Precision@K, Recall@K, F1@K for the CF model."""
    testset = cf._testset.copy()

    # RMSE / MAE
    testset["pred"] = testset.apply(
        lambda r: cf.predict(int(r["userId"]), int(r["movieId"])), axis=1
    )
    errors = testset["rating"] - testset["pred"]
    rmse   = float(np.sqrt((errors ** 2).mean()))
    mae    = float(errors.abs().mean())

    # Precision / Recall / F1
    prec, rec, f1 = precision_recall_at_k(cf.predict, testset,
                                           k=k, threshold=threshold)

    print(f"[Collaborative]  RMSE={rmse:.4f}  MAE={mae:.4f}  "
          f"Precision@{k}={prec:.4f}  Recall@{k}={rec:.4f}  F1@{k}={f1:.4f}")
    return {"RMSE": rmse, "MAE": mae,
            f"Precision@{k}": prec, f"Recall@{k}": rec, f"F1@{k}": f1}


# ══════════════════════════════════════════════════════════════════════════════
#  HYBRID EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_hybrid(hybrid: HybridRecommender,
                    k: int = 10, threshold: float = 3.5):
    """
    RMSE, MAE, Precision@K, Recall@K, F1@K for the Hybrid model.

    Uses hybrid.evaluate() for RMSE/MAE (real hybrid predictions),
    and a hybrid predict_fn for ranking metrics.
    """
    # RMSE / MAE via hybrid.evaluate()
    rmse, mae = hybrid.evaluate()

    # Build a hybrid predict_fn for ranking metrics
    testset  = hybrid.cf._testset.copy()
    id_to_idx = pd.Series(
        hybrid.cb.movies.index, index=hybrid.cb.movies["movieId"]
    ).drop_duplicates()

    train_ratings = hybrid.ratings[~hybrid.ratings.index.isin(testset.index)]

    def hybrid_predict(uid, mid):
        cf_score = hybrid.cf.predict(uid, mid)

        liked = list(
            train_ratings[
                (train_ratings["userId"] == uid) &
                (train_ratings["rating"] >= threshold)
            ]["movieId"]
        )
        if liked and mid in id_to_idx.index:
            liked_in_model = [m for m in liked if m in id_to_idx.index]
            if liked_in_model:
                cand_idx  = id_to_idx[mid]
                liked_idx = [id_to_idx[m] for m in liked_in_model]
                cb_score  = float(hybrid.cb.cosine_sim[cand_idx, liked_idx].mean())
            else:
                cb_score = 0.0
        else:
            cb_score = 0.0

        # Simple weighted combination (no normalisation needed for ranking)
        return hybrid.alpha * cf_score + (1 - hybrid.alpha) * cb_score

    prec, rec, f1 = precision_recall_at_k(hybrid_predict, testset,
                                           k=k, threshold=threshold)

    print(f"[Hybrid]         RMSE={rmse:.4f}  MAE={mae:.4f}  "
          f"Precision@{k}={prec:.4f}  Recall@{k}={rec:.4f}  F1@{k}={f1:.4f}")
    return {"RMSE": rmse, "MAE": mae,
            f"Precision@{k}": prec, f"Recall@{k}": rec, f"F1@{k}": f1}


# ══════════════════════════════════════════════════════════════════════════════
#  5-FOLD CROSS VALIDATION  (CF only — uses the SAME Surprise SVD model)
# ══════════════════════════════════════════════════════════════════════════════

def cross_validate_cf(ratings: pd.DataFrame, n_splits: int = 5,
                      n_factors: int = 50):
    """
    5-Fold CV for the CF model using Surprise SVD — the exact same algorithm
    as CollaborativeFilteringRecommender — eliminating the previous
    inconsistency where scipy.sparse.linalg.svds was used instead.

    Reports RMSE & MAE per fold plus mean ± std.
    """
    print(f"\n── {n_splits}-Fold Cross Validation (CF — Surprise SVD) ──")

    # Build a Surprise Dataset from the ratings DataFrame
    reader  = Reader(rating_scale=(0.5, 5.0))
    dataset = Dataset.load_from_df(
        ratings[["userId", "movieId", "rating"]], reader
    )

    algo    = SVD(n_factors=n_factors, random_state=42)
    cv_results = cross_validate(
        algo, dataset,
        measures=["RMSE", "MAE"],
        cv=n_splits,
        verbose=False,
    )

    rmse_scores = cv_results["test_rmse"]
    mae_scores  = cv_results["test_mae"]

    for fold, (rmse, mae) in enumerate(zip(rmse_scores, mae_scores), 1):
        print(f"  Fold {fold}: RMSE={rmse:.4f}  MAE={mae:.4f}")

    rmse_mean, rmse_std = float(np.mean(rmse_scores)), float(np.std(rmse_scores))
    mae_mean,  mae_std  = float(np.mean(mae_scores)),  float(np.std(mae_scores))

    print(f"  {'─'*43}")
    print(f"  Mean RMSE : {rmse_mean:.4f} ± {rmse_std:.4f}")
    print(f"  Mean MAE  : {mae_mean:.4f}  ± {mae_std:.4f}")
    return rmse_mean, rmse_std, mae_mean, mae_std


# ══════════════════════════════════════════════════════════════════════════════
#  FULL REPORT  — evaluates all 3 models separately + cross-validation
# ══════════════════════════════════════════════════════════════════════════════

def full_report(movies: pd.DataFrame, ratings: pd.DataFrame,
                k: int = 10) -> dict:
    """
    Train all models once, then evaluate each separately.

    Returns a dict with keys: 'CB', 'CF', 'Hybrid'
    """
    print("=" * 60)
    print("              EVALUATION REPORT")
    print("=" * 60)

    # ── Train models ──────────────────────────────────────────────────
    print("\n[*] Training models…")
    cf = CollaborativeFilteringRecommender(n_factors=50)
    cf.fit(ratings, movies)

    cb = ContentBasedRecommender()
    cb.fit(movies)

    hybrid = HybridRecommender(alpha=0.6)
    hybrid.cb      = cb
    hybrid.cf      = cf
    hybrid.movies  = movies
    hybrid.ratings = ratings

    testset = cf._testset

    # ── Per-model evaluation ──────────────────────────────────────────
    print(f"\n── Per-model Evaluation (test split 20%) ──")
    cb_metrics     = evaluate_content_based(cb, ratings, testset, k=k)
    cf_metrics     = evaluate_collaborative(cf, k=k)
    hybrid_metrics = evaluate_hybrid(hybrid, k=k)

    # ── 5-Fold CV ─────────────────────────────────────────────────────
    rmse_mean, rmse_std, mae_mean, mae_std = cross_validate_cf(ratings)

    # ── Comparison table ──────────────────────────────────────────────
    print(f"\n── Model Comparison @ K={k} ──────────────────────────────")
    header = f"  {'Model':<18} {'RMSE':>8} {'MAE':>8} {'Prec@K':>8} {'Rec@K':>8} {'F1@K':>8}"
    print(header)
    print(f"  {'─'*60}")

    for name, m in [("Content-Based", cb_metrics),
                    ("Collaborative",  cf_metrics),
                    ("Hybrid",         hybrid_metrics)]:
        rmse_s = f"{m['RMSE']:.4f}" if m["RMSE"] is not None else "  N/A  "
        mae_s  = f"{m['MAE']:.4f}"  if m["MAE"]  is not None else "  N/A  "
        print(f"  {name:<18} {rmse_s:>8} {mae_s:>8} "
              f"{m[f'Precision@{k}']:>8.4f} "
              f"{m[f'Recall@{k}']:>8.4f} "
              f"{m[f'F1@{k}']:>8.4f}")

    print(f"\n── 5-Fold CV Summary (CF — Surprise SVD) ────────────────")
    print(f"  RMSE : {rmse_mean:.4f} ± {rmse_std:.4f}")
    print(f"  MAE  : {mae_mean:.4f}  ± {mae_std:.4f}")
    print("=" * 60)

    return {"CB": cb_metrics, "CF": cf_metrics, "Hybrid": hybrid_metrics}


if __name__ == "__main__":
    movies, ratings = load_and_preprocess()
    full_report(movies, ratings)