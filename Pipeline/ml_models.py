import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.metrics import classification_report, matthews_corrcoef, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


TUNING_SCORING = "matthews_corrcoef"   # metrica per la scelta degli iperparametri ("roc_auc_ovr" per l'AUC)
CV_SCORING = {"MCC": "matthews_corrcoef", "AUC": "roc_auc_ovr_weighted"}


# =============================================================================
#  METRICHE
# =============================================================================
def auc_ovr(y_true, proba, labels):
    """AUC multiclasse one-vs-rest, media pesata sulle classi."""
    return roc_auc_score(y_true, proba, multi_class="ovr", average="weighted", labels=labels)


def bootstrap_ci(y_true, y_score, metric, rng, n_boot=2000, min_classes=2):
    """CI 95% di una metrica ricampionando il test set. y_score: predizioni o probabilita'."""
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    scores = []
    for _ in range(n_boot):
        idx = rng.choice(len(y_true), size=len(y_true), replace=True)
        if len(np.unique(y_true[idx])) >= min_classes:
            try:
                scores.append(metric(y_true[idx], y_score[idx]))
            except ValueError:
                continue
    if len(scores) < 100:
        return (None, None)
    return (round(np.percentile(scores, 2.5), 3), round(np.percentile(scores, 97.5), 3))


def cv_summary(fold_scores, rng, n_boot=10000):
    """Media dei fold di CV con CI 95% (bootstrap sui fold)."""
    fold_scores = np.asarray(fold_scores)
    boot = [np.mean(rng.choice(fold_scores, size=len(fold_scores), replace=True)) for _ in range(n_boot)]
    return round(fold_scores.mean(), 3), (round(np.percentile(boot, 2.5), 3), round(np.percentile(boot, 97.5), 3))


def test_metrics(y_true, y_pred, proba, labels, rng):
    """MCC e AUC sul test con CI bootstrap."""
    n_classes = len(labels)
    return {
        "MCC_test": round(matthews_corrcoef(y_true, y_pred), 3),
        "MCC_test_ci": bootstrap_ci(y_true, y_pred, matthews_corrcoef, rng),
        "AUC_test": round(auc_ovr(y_true, proba, labels), 3),
        "AUC_test_ci": bootstrap_ci(y_true, proba, lambda t, p: auc_ovr(t, p, labels), rng,
                                    min_classes=n_classes),
    }


# =============================================================================
#  PIPELINE
# =============================================================================
class BasePipeline:
    def __init__(self, seed=42, kf=None, verbose=True):
        self.seed = seed
        self.verbose = verbose
        self.scaler = StandardScaler()
        self.imputer = IterativeImputer(random_state=seed, keep_empty_features=True, verbose=0)
        self.kf = kf if kf is not None else StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        self.random_search_grid_cv = {
            'scoring': TUNING_SCORING,
            'cv': self.kf,
            'verbose': 0,
            'random_state': seed,
            'n_jobs': 1
        }

    def log(self, *args):
        if self.verbose:
            print(*args)

    def preprocess(self, X_train, X_test):
        """Imputazione + scaling fittati sul train. Mantiene i DataFrame se in input."""
        is_df = isinstance(X_train, pd.DataFrame)
        train_vals = X_train.values if is_df else X_train
        test_vals = X_test.values if is_df else X_test

        self.imputer.fit(train_vals)
        train_vals = self.scaler.fit_transform(self.imputer.transform(train_vals))
        test_vals = self.scaler.transform(self.imputer.transform(test_vals))

        if is_df:
            return (pd.DataFrame(train_vals, columns=X_train.columns, index=X_train.index),
                    pd.DataFrame(test_vals, columns=X_test.columns, index=X_test.index))
        return train_vals, test_vals


class RandomForestPipeline(BasePipeline):
    def __init__(self, seed=42, kf=None, verbose=True):
        super().__init__(seed, kf=kf, verbose=verbose)
        self.random_forest_params = {
            'min_samples_leaf': [2, 5, 10],
            'n_estimators':     [100, 300, 500],
            'max_depth':        [5, 10, 20],
            'max_features':     ['sqrt'],
        }
        self.label_encoder = LabelEncoder()

    def run_rf(self, X_train, X_test, y_train, y_test, compute_shap=True, shap_plot_path=None):
        """
        Ritorna: metrics, selected_feat, rf_model, y_pred_proba, y_test_enc, X_test, shap_values
        metrics = {MCC_cv, MCC_cv_ci, AUC_cv, AUC_cv_ci, MCC_test, MCC_test_ci, AUC_test, AUC_test_ci}
        """
        y_train_enc = self.label_encoder.fit_transform(y_train)
        y_test_enc = self.label_encoder.transform(y_test)
        class_names = list(self.label_encoder.classes_.astype(str))
        n_classes = len(class_names)
        labels = list(range(n_classes))
        self.log(f"Classi: {class_names} (n={n_classes})")

        X_train, X_test = self.preprocess(X_train, X_test)

        # Ricerca iperparametri
        search = RandomizedSearchCV(
            estimator=RandomForestClassifier(random_state=self.seed, class_weight='balanced'),
            param_distributions=self.random_forest_params,
            **self.random_search_grid_cv
        )
        search.fit(X_train, y_train_enc)
        rf_model = search.best_estimator_

        # MCC e AUC in CV con CI (bootstrap sui fold)
        rng = np.random.RandomState(self.seed)
        cv = cross_validate(rf_model, X_train, y_train_enc, cv=self.kf, scoring=CV_SCORING)
        metrics = {}
        for name in CV_SCORING:
            metrics[f"{name}_cv"], metrics[f"{name}_cv_ci"] = cv_summary(cv[f"test_{name}"], rng)
        self.log(f"Cross-validated MCC: {metrics['MCC_cv']} {metrics['MCC_cv_ci']}  "
                 f"AUC: {metrics['AUC_cv']} {metrics['AUC_cv_ci']}")

        # Fit finale e metriche sul test
        rf_model.fit(X_train, y_train_enc)
        y_pred_proba = rf_model.predict_proba(X_test)
        y_pred = rf_model.predict(X_test)
        metrics.update(test_metrics(y_test_enc, y_pred, y_pred_proba, labels, rng))
        self.log(f"Test MCC: {metrics['MCC_test']} {metrics['MCC_test_ci']}  "
                 f"AUC: {metrics['AUC_test']} {metrics['AUC_test_ci']}")

        if self.verbose:
            print("\nClassification Report:")
            print(classification_report(y_test_enc, y_pred, target_names=class_names, zero_division=0))

        # Feature importance (impurity)
        importance = pd.DataFrame({'Feature': rf_model.feature_names_in_,
                                   'Importance': rf_model.feature_importances_}
                                  ).sort_values('Importance', ascending=False)
        selected_feat = importance.loc[importance['Importance'] > importance['Importance'].mean(),
                                       'Feature'].tolist()
        if self.verbose:
            print(f"\nFeature Importance (Random Forest) - {len(importance)} feature:")
            print(importance.to_string(index=False))
            print(f"\nSelected Features (importance > mean): {selected_feat}")

        # SHAP (multiclasse)
        shap_values = None
        if compute_shap:
            shap_values = shap.TreeExplainer(rf_model).shap_values(X_test)
            if not isinstance(shap_values, list):
                shap_values = [shap_values[:, :, i] for i in range(n_classes)]

            fig, axes = plt.subplots(n_classes, 1, figsize=(10, 7 * n_classes))
            axes = np.atleast_1d(axes)
            for i, cls_name in enumerate(class_names):
                plt.sca(axes[i])
                shap.summary_plot(shap_values[i], X_test, max_display=20, show=False, plot_size=None)
                axes[i].set_title(f"SHAP Beeswarm - {cls_name}", fontsize=14, fontweight='bold', pad=12)
                axes[i].set_xlabel("SHAP value (impact on model output)", fontsize=11)
            fig.suptitle("SHAP Beeswarm - Random Forest (Multiclass)", fontsize=16, fontweight='bold', y=1.01)
            fig.tight_layout(h_pad=4)
            fig.savefig(shap_plot_path or "shap_beeswarm_multiclass.png",
                        dpi=200, bbox_inches='tight', facecolor='white')
            plt.close(fig)

        return metrics, selected_feat, rf_model, y_pred_proba, y_test_enc, X_test, shap_values


class LogisticRegressionPipeline(BasePipeline):
    def __init__(self, seed=42, C_vector=np.logspace(-3, 2, num=11), kf=None, verbose=True):
        super().__init__(seed, kf=kf, verbose=verbose)
        self.C_vector = C_vector
        self.logreg_params = {
            'max_iter': 10000,
            'solver': 'lbfgs',   # penalita' l2 (default)
            'random_state': seed
        }

    def find_best_C(self, X: pd.DataFrame, y: pd.Series):
        """
        CV sul train: per ogni C calcola MCC e AUC nei fold e sceglie il C che massimizza
        TUNING_SCORING. Ritorna (best_C, metrics_cv) con MCC_cv, MCC_cv_ci, AUC_cv, AUC_cv_ci.
        """
        X, y = np.asarray(X), np.asarray(y)
        labels = np.unique(y)
        key = "AUC" if "auc" in TUNING_SCORING else "MCC"
        results = []

        for c in self.C_vector:
            scores = {"MCC": [], "AUC": []}
            for train_idx, val_idx in self.kf.split(X, y):
                if len(np.unique(y[val_idx])) < len(labels) or len(np.unique(y[train_idx])) < len(labels):
                    continue
                X_tr, X_val = self.preprocess(X[train_idx], X[val_idx])
                model = LogisticRegression(C=c, **self.logreg_params).fit(X_tr, y[train_idx])
                scores["MCC"].append(matthews_corrcoef(y[val_idx], model.predict(X_val)))
                scores["AUC"].append(auc_ovr(y[val_idx], model.predict_proba(X_val), model.classes_))
            if scores["MCC"]:
                results.append({"C": c, **scores})

        if not results:
            return 1.0, {"MCC_cv": None, "MCC_cv_ci": None, "AUC_cv": None, "AUC_cv_ci": None}

        best = max(results, key=lambda r: np.mean(r[key]))
        rng = np.random.RandomState(self.seed)
        metrics = {}
        for name in ("MCC", "AUC"):
            metrics[f"{name}_cv"], metrics[f"{name}_cv_ci"] = cv_summary(best[name], rng)
        self.log(f"Best C value: {best['C']}")
        self.log(f"Cross-validated MCC: {metrics['MCC_cv']} {metrics['MCC_cv_ci']}  "
                 f"AUC: {metrics['AUC_cv']} {metrics['AUC_cv_ci']}")
        return best["C"], metrics

    def run_lg(self, X_train: pd.DataFrame, X_test: pd.DataFrame,
               y_train: pd.Series, y_test: pd.Series, best_C: float):
        """Modello finale con il C scelto. Ritorna metrics, model, y_pred, y_pred_proba, y_test, X_test_scaled."""
        if len(np.unique(y_train)) < 2:
            raise ValueError("Training set contains only one class.")
        if len(np.unique(y_test)) < 2:
            raise ValueError("Test set contains only one class.")

        X_train_scaled, X_test_scaled = self.preprocess(np.asarray(X_train), np.asarray(X_test))
        model = LogisticRegression(C=best_C, **self.logreg_params).fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)

        rng = np.random.RandomState(self.seed)
        metrics = test_metrics(np.asarray(y_test), y_pred, y_pred_proba, model.classes_, rng)
        self.log(f"Test MCC: {metrics['MCC_test']} {metrics['MCC_test_ci']}  "
                 f"AUC: {metrics['AUC_test']} {metrics['AUC_test_ci']}")

        return metrics, model, y_pred, y_pred_proba, np.asarray(y_test), X_test_scaled