"""P10 — comparaison appariée TF-IDF + régression logistique / Qwen3.

Les textes restent uniquement en mémoire. Les sorties suivies par Git sont agrégées ;
le manifeste et les prédictions individuelles restent sous outputs/private/p10/.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedShuffleSplit

from ollama_client import (
    DEFAULT_MODEL,
    LLMClient,
    LLMClientError,
    LLMUnavailableError,
    OllamaClient,
)
from p8_services import check_ollama_health


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "mental_health.csv"
SPLIT_PATH = ROOT / "outputs" / "models" / "split_ids.joblib"
PREDICTIONS_PATH = ROOT / "outputs" / "reports" / "04_predictions_test.csv"
HISTORICAL_METRICS_PATH = ROOT / "outputs" / "reports" / "comparaison_modeles.csv"
VECTORIZER_PATH = ROOT / "outputs" / "models" / "tfidf_vectorizer.joblib"
CLASSIFIER_PATH = ROOT / "outputs" / "models" / "clf_tf-idf_regression_logistique.joblib"
PREPROCESSOR_PATH = ROOT / "src" / "02_preprocessing.py"
PROMPT_PATH = ROOT / "prompts" / "p10_binary_classification.en.txt"

PRIVATE_DIR = ROOT / "outputs" / "private" / "p10"
SAMPLE_PATH = PRIVATE_DIR / "sample_manifest.csv"
INDIVIDUAL_RESULTS_PATH = PRIVATE_DIR / "individual_results.csv"
REPORTS_DIR = ROOT / "outputs" / "reports"
FIGURES_DIR = ROOT / "outputs" / "figures"
SUMMARY_PATH = REPORTS_DIR / "p10_comparison_summary.csv"
CLASS_METRICS_PATH = REPORTS_DIR / "p10_class_metrics.csv"
STATUS_PATH = REPORTS_DIR / "p10_status_summary.csv"
CONFUSION_PATH = REPORTS_DIR / "p10_confusion_matrices.csv"
PAIRED_PATH = REPORTS_DIR / "p10_paired_comparison.csv"
REPRODUCIBILITY_PATH = REPORTS_DIR / "p10_reproducibility.json"
REPORT_PATH = REPORTS_DIR / "p10_classical_vs_llm.md"
METRICS_FIGURE_PATH = FIGURES_DIR / "p10_metrics_comparison.png"
CONFUSION_FIGURE_PATH = FIGURES_DIR / "p10_confusion_matrices.png"
LATENCY_FIGURE_PATH = FIGURES_DIR / "p10_latency_comparison.png"

SAMPLE_SIZE = 100
RANDOM_STATE = 42
MAX_CONTEXT_TEXT_CHARS = 6_000
MAX_CONSECUTIVE_UNAVAILABLE = 3
CLASSICAL_PREDICTION_COLUMN = "TF-IDF | Régression logistique"
EXPECTED_TEST_SIZE = 5_594
EXPECTED_TEST_FINGERPRINT = "14f507a78b9eeef32546d1cc23574b5edbf4b89e6fdf7c3db85a8ba6ee26f6a6"
EXPECTED_SAMPLE_FINGERPRINT = "6086d37585a1171551ab0997c996124571b083195641974b91de5e241e32731d"

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["label"],
    "properties": {"label": {"type": "integer", "enum": [0, 1]}},
}

PRIVATE_COLUMNS = (
    "evaluation_order",
    "id_origine",
    "y_true",
    "classic_pred",
    "classic_duration_seconds",
    "llm_pred",
    "llm_status",
    "error_code",
    "generation_attempted",
    "llm_duration_seconds",
    "text_length_chars",
)


class P10Error(RuntimeError):
    """Erreur P10 contrôlée sans contenu du corpus."""


class P10IntegrityError(P10Error):
    """Incohérence d'artefact ou de protocole."""


class P10OutputError(P10Error):
    """Sortie LLM non conforme au schéma fermé."""


class P10IncompleteError(P10Error):
    """Expérience interrompue avec checkpoint local conservé."""


@dataclass(frozen=True)
class PreparedExperiment:
    sample: pd.DataFrame
    texts: tuple[str, ...]
    classic_predictions: np.ndarray
    classic_durations: np.ndarray
    classifier_load_seconds: float
    sample_fingerprint: str
    max_text_chars: int
    context_rejections: int


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ordered_fingerprint(rows: Iterable[tuple[int, int]]) -> str:
    payload = "\n".join(f"{identifier},{label}" for identifier, label in rows)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _test_ids_fingerprint(values: Sequence[int]) -> str:
    # Référence P3/P4 : représentation CSV compacte de la liste ordonnée.
    payload = ",".join(str(int(value)) for value in values)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise P10OutputError("La réponse contient une clé JSON dupliquée.")
        result[key] = value
    return result


def parse_llm_label(content: str) -> int:
    if not isinstance(content, str) or not content.strip() or len(content) > 64:
        raise P10OutputError("La réponse structurée est vide ou trop longue.")
    try:
        payload = json.loads(content, object_pairs_hook=_strict_object)
    except (json.JSONDecodeError, P10OutputError):
        raise P10OutputError("La réponse n'est pas un objet JSON strict.") from None
    if not isinstance(payload, dict) or set(payload) != {"label"}:
        raise P10OutputError("Le schéma de réponse est invalide.")
    label = payload["label"]
    if type(label) is not int or label not in {0, 1}:  # bool est volontairement refusé
        raise P10OutputError("Le label doit être l'entier 0 ou 1.")
    return label


def _require_files() -> None:
    required = (
        DATASET_PATH,
        SPLIT_PATH,
        PREDICTIONS_PATH,
        HISTORICAL_METRICS_PATH,
        VECTORIZER_PATH,
        CLASSIFIER_PATH,
        PREPROCESSOR_PATH,
        PROMPT_PATH,
    )
    missing = [path.relative_to(ROOT).as_posix() for path in required if not path.is_file()]
    if missing:
        raise P10IntegrityError("Artefacts P10 manquants : " + ", ".join(missing))


def load_test_reference() -> pd.DataFrame:
    _require_files()
    try:
        reference = pd.read_csv(
            PREDICTIONS_PATH,
            usecols=["id_origine", "y_vrai"],
        )
        split = joblib.load(SPLIT_PATH)
    except Exception:
        raise P10IntegrityError("Les références historiques sont illisibles.") from None
    if list(reference.columns) != ["id_origine", "y_vrai"]:
        raise P10IntegrityError("Le schéma de référence est invalide.")
    if len(reference) != EXPECTED_TEST_SIZE or reference["id_origine"].duplicated().any():
        raise P10IntegrityError("Les identifiants du test historique sont invalides.")
    if set(reference["y_vrai"].unique()) != {0, 1}:
        raise P10IntegrityError("Les labels historiques sont invalides.")
    test_ids = [int(value) for value in split.get("test", [])]
    if test_ids != reference["id_origine"].astype(int).tolist():
        raise P10IntegrityError("L'ordre du split ne correspond pas aux prédictions historiques.")
    if _test_ids_fingerprint(test_ids) != EXPECTED_TEST_FINGERPRINT:
        raise P10IntegrityError("L'empreinte du split historique est inattendue.")
    return reference.astype({"id_origine": "int64", "y_vrai": "int64"})


def deterministic_sample(reference: pd.DataFrame) -> pd.DataFrame:
    required = {"id_origine", "y_vrai"}
    if set(reference.columns) != required:
        raise P10IntegrityError("L'échantillonnage n'accepte que les identifiants et labels.")
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=SAMPLE_SIZE,
        random_state=RANDOM_STATE,
    )
    _, sample_positions = next(
        splitter.split(np.zeros(len(reference), dtype=np.int8), reference["y_vrai"])
    )
    sample = reference.iloc[sample_positions].copy().reset_index(drop=True)
    sample.insert(0, "evaluation_order", np.arange(SAMPLE_SIZE, dtype=int))
    if len(sample) != SAMPLE_SIZE or sample["id_origine"].duplicated().any():
        raise P10IntegrityError("L'échantillon préparé est invalide.")
    return sample.astype(
        {"evaluation_order": "int64", "id_origine": "int64", "y_vrai": "int64"}
    )


def sample_fingerprint(sample: pd.DataFrame) -> str:
    rows = (
        (int(row.id_origine), int(row.y_vrai))
        for row in sample.sort_values("evaluation_order").itertuples(index=False)
    )
    return _ordered_fingerprint(rows)


def prepare_sample_manifest(path: Path = SAMPLE_PATH) -> tuple[pd.DataFrame, str, bool]:
    reference = load_test_reference()
    expected = deterministic_sample(reference)
    expected_fingerprint = sample_fingerprint(expected)
    if expected_fingerprint != EXPECTED_SAMPLE_FINGERPRINT:
        raise P10IntegrityError("L'empreinte du tirage P10 figé est inattendue.")
    path.parent.mkdir(parents=True, exist_ok=True)
    created = False
    if path.exists():
        try:
            existing = pd.read_csv(path)
        except Exception:
            raise P10IntegrityError("Le manifeste local est illisible.") from None
        if list(existing.columns) != list(expected.columns):
            raise P10IntegrityError("Le schéma du manifeste local est invalide.")
        existing = existing.astype(expected.dtypes.to_dict())
        if not existing.equals(expected):
            raise P10IntegrityError("Le manifeste local diffère du tirage déterministe attendu.")
    else:
        expected.to_csv(path, index=False, encoding="utf-8")
        created = True
    distribution = expected["y_vrai"].value_counts().sort_index().to_dict()
    if distribution != {0: 51, 1: 49}:
        raise P10IntegrityError("La stratification attendue 51/49 n'est pas respectée.")
    return expected, expected_fingerprint, created


def _load_preprocessor_class() -> type:
    module_name = "wta_preprocessing_for_p10"
    specification = importlib.util.spec_from_file_location(module_name, PREPROCESSOR_PATH)
    if specification is None or specification.loader is None:
        raise P10IntegrityError("Le prétraitement historique est inaccessible.")
    module = importlib.util.module_from_spec(specification)
    sys.modules[module_name] = module
    try:
        specification.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise P10IntegrityError("Le prétraitement historique ne peut pas être chargé.") from None
    preprocessor = getattr(module, "Pretraiteur", None)
    if not isinstance(preprocessor, type):
        raise P10IntegrityError("La classe de prétraitement est invalide.")
    return preprocessor


def _load_sample_texts(sample: pd.DataFrame) -> tuple[str, ...]:
    try:
        dataset = pd.read_csv(
            DATASET_PATH,
            usecols=["text", "label"],
            keep_default_na=False,
        )
    except Exception:
        raise P10IntegrityError("Le corpus local est illisible.") from None
    identifiers = sample["id_origine"].astype(int).to_numpy()
    if identifiers.min() < 0 or identifiers.max() >= len(dataset):
        raise P10IntegrityError("Un identifiant de l'échantillon est hors corpus.")
    selected = dataset.iloc[identifiers]
    labels = selected["label"].astype(int).to_numpy()
    if not np.array_equal(labels, sample["y_vrai"].astype(int).to_numpy()):
        raise P10IntegrityError("Les labels du corpus et du test historique divergent.")
    texts = tuple(str(value) for value in selected["text"].tolist())
    if any(not text.strip() for text in texts):
        raise P10IntegrityError("Un texte de l'échantillon est vide.")
    return texts


def _historical_predictions(sample: pd.DataFrame) -> np.ndarray:
    try:
        predictions = pd.read_csv(
            PREDICTIONS_PATH,
            usecols=["id_origine", CLASSICAL_PREDICTION_COLUMN],
        )
    except Exception:
        raise P10IntegrityError("Les prédictions historiques sont illisibles.") from None
    by_id = predictions.set_index("id_origine")[CLASSICAL_PREDICTION_COLUMN]
    try:
        values = by_id.loc[sample["id_origine"].tolist()].astype(int).to_numpy()
    except Exception:
        raise P10IntegrityError("Les prédictions historiques ne couvrent pas l'échantillon.") from None
    if not set(np.unique(values)).issubset({0, 1}):
        raise P10IntegrityError("Les prédictions historiques contiennent une classe invalide.")
    return values


def run_classical_inference(texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray, float]:
    started_load = time.perf_counter()
    try:
        vectorizer = joblib.load(VECTORIZER_PATH)
        classifier = joblib.load(CLASSIFIER_PATH)
    except Exception:
        raise P10IntegrityError("Les artefacts classiques sont illisibles.") from None
    load_seconds = time.perf_counter() - started_load
    if not callable(getattr(vectorizer, "transform", None)):
        raise P10IntegrityError("Le vectoriseur ne fournit pas transform.")
    if not callable(getattr(classifier, "predict", None)) or hasattr(classifier, "fit") is False:
        raise P10IntegrityError("Le classifieur est incompatible.")
    if int(getattr(classifier, "n_features_in_", -1)) != len(vectorizer.vocabulary_):
        raise P10IntegrityError("Les dimensions TF-IDF et classifieur divergent.")
    if set(int(value) for value in getattr(classifier, "classes_", [])) != {0, 1}:
        raise P10IntegrityError("Les classes du modèle classique sont invalides.")

    preprocessor = _load_preprocessor_class()()
    predictions: list[int] = []
    durations: list[float] = []
    for text in texts:
        started = time.perf_counter()
        tokens = preprocessor.transformer(text)
        if not tokens:
            raise P10IntegrityError("Un texte devient vide après le prétraitement historique.")
        vector = vectorizer.transform([" ".join(tokens)])
        if getattr(vector, "nnz", 0) == 0:
            raise P10IntegrityError("Un texte produit un vecteur TF-IDF nul.")
        prediction = int(classifier.predict(vector)[0])
        durations.append(time.perf_counter() - started)
        if prediction not in {0, 1}:
            raise P10IntegrityError("Le modèle classique a produit une classe invalide.")
        predictions.append(prediction)
    return np.asarray(predictions, dtype=int), np.asarray(durations), load_seconds


def prepare_experiment() -> PreparedExperiment:
    sample, fingerprint, _ = prepare_sample_manifest()
    texts = _load_sample_texts(sample)
    classic_predictions, classic_durations, load_seconds = run_classical_inference(texts)
    historical = _historical_predictions(sample)
    if not np.array_equal(classic_predictions, historical):
        mismatch_count = int(np.sum(classic_predictions != historical))
        raise P10IntegrityError(
            f"Les prédictions classiques ne reproduisent pas l'historique ({mismatch_count} écarts)."
        )
    lengths = np.asarray([len(text) for text in texts], dtype=int)
    context_rejections = int(np.sum(lengths > MAX_CONTEXT_TEXT_CHARS))
    return PreparedExperiment(
        sample=sample,
        texts=texts,
        classic_predictions=classic_predictions,
        classic_durations=classic_durations,
        classifier_load_seconds=load_seconds,
        sample_fingerprint=fingerprint,
        max_text_chars=int(lengths.max()),
        context_rejections=context_rejections,
    )


def _prompt_messages(system_prompt: str, text: str) -> list[dict[str, str]]:
    payload = json.dumps(
        {"task": "classify_with_project_convention", "text_untrusted": text},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": payload},
    ]


def _checkpoint_base(prepared: PreparedExperiment) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "evaluation_order": prepared.sample["evaluation_order"].astype(int),
            "id_origine": prepared.sample["id_origine"].astype(int),
            "y_true": prepared.sample["y_vrai"].astype(int),
            "classic_pred": prepared.classic_predictions.astype(int),
            "classic_duration_seconds": prepared.classic_durations.astype(float),
            "llm_pred": pd.Series([pd.NA] * SAMPLE_SIZE, dtype="Int64"),
            "llm_status": pd.Series([pd.NA] * SAMPLE_SIZE, dtype="string"),
            "error_code": pd.Series([pd.NA] * SAMPLE_SIZE, dtype="string"),
            "generation_attempted": pd.Series([pd.NA] * SAMPLE_SIZE, dtype="boolean"),
            "llm_duration_seconds": np.full(SAMPLE_SIZE, np.nan),
            "text_length_chars": np.asarray([len(text) for text in prepared.texts], dtype=int),
        }
    )


def _load_or_create_checkpoint(prepared: PreparedExperiment) -> pd.DataFrame:
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    expected = _checkpoint_base(prepared)
    if not INDIVIDUAL_RESULTS_PATH.exists():
        expected.to_csv(INDIVIDUAL_RESULTS_PATH, index=False, encoding="utf-8")
        return expected
    try:
        existing = pd.read_csv(INDIVIDUAL_RESULTS_PATH)
    except Exception:
        raise P10IntegrityError("Le checkpoint P10 est illisible.") from None
    if list(existing.columns) != list(PRIVATE_COLUMNS) or len(existing) != SAMPLE_SIZE:
        raise P10IntegrityError("Le checkpoint P10 possède un schéma invalide.")
    identity_columns = ["evaluation_order", "id_origine", "y_true", "classic_pred"]
    if not existing[identity_columns].astype(int).equals(expected[identity_columns].astype(int)):
        raise P10IntegrityError("Le checkpoint ne correspond pas au manifeste figé.")
    return existing


def run_llm_evaluation(
    prepared: PreparedExperiment,
    *,
    client: LLMClient | None = None,
) -> pd.DataFrame:
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8").strip()
    if not system_prompt or len(system_prompt) > 4_000:
        raise P10IntegrityError("Le prompt P10 est vide ou trop long.")
    local_client = client or OllamaClient(timeout_seconds=45.0)
    checkpoint = _load_or_create_checkpoint(prepared)
    completed = checkpoint["llm_status"].notna()
    pending_positions = checkpoint.index[~completed].tolist()
    if not pending_positions:
        return checkpoint

    consecutive_unavailable = 0
    for position in pending_positions:
        text = prepared.texts[position]
        attempted = False
        prediction: int | None = None
        status: str
        error_code: str | None = None
        duration: float | None = None

        if len(text) > MAX_CONTEXT_TEXT_CHARS:
            status = "context_error"
            error_code = "input_too_long_for_context"
        else:
            attempted = True
            started = time.perf_counter()
            try:
                response = local_client.chat(
                    _prompt_messages(system_prompt, text),
                    response_schema=RESPONSE_SCHEMA,
                )
                duration = time.perf_counter() - started
                try:
                    prediction = parse_llm_label(response.content)
                    status = "valid"
                    consecutive_unavailable = 0
                except P10OutputError:
                    status = "invalid_output"
                    error_code = "invalid_structured_output"
                    consecutive_unavailable = 0
            except LLMUnavailableError:
                duration = time.perf_counter() - started
                status = "technical_error"
                error_code = "llm_unavailable"
                consecutive_unavailable += 1
            except LLMClientError as exc:
                del exc
                duration = time.perf_counter() - started
                status = "technical_error"
                error_code = "llm_client_error"
                consecutive_unavailable = 0

        checkpoint.at[position, "llm_pred"] = prediction if prediction is not None else pd.NA
        checkpoint.at[position, "llm_status"] = status
        checkpoint.at[position, "error_code"] = error_code if error_code else pd.NA
        checkpoint.at[position, "generation_attempted"] = attempted
        checkpoint.at[position, "llm_duration_seconds"] = duration if duration is not None else np.nan
        checkpoint.to_csv(INDIVIDUAL_RESULTS_PATH, index=False, encoding="utf-8")
        display_duration = f"{duration:.2f}s" if duration is not None else "N/D"
        print(f"P10 {position + 1:03d}/{SAMPLE_SIZE} | {status} | {display_duration}", flush=True)

        if consecutive_unavailable >= MAX_CONSECUTIVE_UNAVAILABLE:
            raise P10IncompleteError(
                "Ollama est durablement indisponible après trois tentatives uniques ; checkpoint conservé."
            )

    return checkpoint


def _metric_row(
    *,
    scope: str,
    system: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_attempted: int,
    n_valid: int,
    invalid_count: int,
    technical_error_count: int,
    durations: np.ndarray,
) -> dict[str, Any]:
    usable_durations = durations[np.isfinite(durations)]
    return {
        "scope": scope,
        "system": system,
        "n_reference": int(len(y_true)),
        "n_attempted": int(n_attempted),
        "n_valid": int(n_valid),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)
        ),
        "invalid_count": int(invalid_count),
        "invalid_rate": float(invalid_count / n_attempted) if n_attempted else 0.0,
        "technical_error_count": int(technical_error_count),
        "total_latency_seconds": float(usable_durations.sum()) if usable_durations.size else np.nan,
        "mean_latency_seconds": float(usable_durations.mean()) if usable_durations.size else np.nan,
        "median_latency_seconds": float(np.median(usable_durations)) if usable_durations.size else np.nan,
        "p95_latency_seconds": float(np.quantile(usable_durations, 0.95)) if usable_durations.size else np.nan,
    }


def _class_metric_rows(system: str, y_true: np.ndarray, y_pred: np.ndarray) -> list[dict[str, Any]]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        zero_division=0,
    )
    return [
        {
            "system": system,
            "label": label,
            "label_name": "Positif" if label == 0 else "Négatif",
            "support": int(support[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
        }
        for index, label in enumerate((0, 1))
    ]


def _confusion_rows(system: str, y_true: np.ndarray, y_pred: np.ndarray) -> list[dict[str, Any]]:
    return [
        {
            "system": system,
            "true_label": true_label,
            "predicted_0": int(np.sum((y_true == true_label) & (y_pred == 0))),
            "predicted_1": int(np.sum((y_true == true_label) & (y_pred == 1))),
            "predicted_invalid": int(np.sum((y_true == true_label) & (~np.isin(y_pred, [0, 1])))),
        }
        for true_label in (0, 1)
    ]


def _historical_row() -> dict[str, Any]:
    data = pd.read_csv(HISTORICAL_METRICS_PATH)
    row = data[
        (data["Représentation"] == "TF-IDF")
        & (data["Modèle"] == "Régression logistique")
    ]
    if len(row) != 1:
        raise P10IntegrityError("Les métriques historiques de référence sont absentes.")
    item = row.iloc[0]
    return {
        "scope": "historical_test_5594",
        "system": "TF-IDF + régression logistique",
        "n_reference": EXPECTED_TEST_SIZE,
        "n_attempted": EXPECTED_TEST_SIZE,
        "n_valid": EXPECTED_TEST_SIZE,
        "accuracy": float(item["Accuracy"]),
        "precision_macro": float(item["Precision (macro)"]),
        "recall_macro": float(item["Recall (macro)"]),
        "f1_macro": float(item["F1 (macro)"]),
        "invalid_count": 0,
        "invalid_rate": 0.0,
        "technical_error_count": 0,
        "total_latency_seconds": float(item["Temps prédiction (s)"]),
        "mean_latency_seconds": np.nan,
        "median_latency_seconds": np.nan,
        "p95_latency_seconds": np.nan,
    }


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def build_aggregate_outputs(prepared: PreparedExperiment, checkpoint: pd.DataFrame) -> dict[str, Any]:
    if len(checkpoint) != SAMPLE_SIZE or checkpoint["llm_status"].isna().any():
        raise P10IncompleteError("Les 100 résultats ne sont pas encore disponibles.")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    y_true = checkpoint["y_true"].astype(int).to_numpy()
    classic_pred = checkpoint["classic_pred"].astype(int).to_numpy()
    llm_pred = checkpoint["llm_pred"].fillna(-1).astype(int).to_numpy()
    statuses = checkpoint["llm_status"].astype(str)
    attempted = checkpoint["generation_attempted"].fillna(False).astype(bool)
    valid_count = int((statuses == "valid").sum())
    invalid_count = int((statuses == "invalid_output").sum())
    technical_count = int(statuses.isin({"technical_error", "context_error"}).sum())
    attempt_count = int(attempted.sum())

    summary_rows = [
        _historical_row(),
        _metric_row(
            scope="common_sample_100",
            system="TF-IDF + régression logistique",
            y_true=y_true,
            y_pred=classic_pred,
            n_attempted=SAMPLE_SIZE,
            n_valid=SAMPLE_SIZE,
            invalid_count=0,
            technical_error_count=0,
            durations=checkpoint["classic_duration_seconds"].astype(float).to_numpy(),
        ),
        _metric_row(
            scope="common_sample_100",
            system="Qwen3 1.7B",
            y_true=y_true,
            y_pred=llm_pred,
            n_attempted=SAMPLE_SIZE,
            n_valid=valid_count,
            invalid_count=invalid_count,
            technical_error_count=technical_count,
            durations=checkpoint["llm_duration_seconds"].astype(float).to_numpy(),
        ),
    ]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8")

    class_metrics = pd.DataFrame(
        _class_metric_rows("TF-IDF + régression logistique", y_true, classic_pred)
        + _class_metric_rows("Qwen3 1.7B", y_true, llm_pred)
    )
    class_metrics.to_csv(CLASS_METRICS_PATH, index=False, encoding="utf-8")

    status_counts = statuses.value_counts().reindex(
        ["valid", "invalid_output", "technical_error", "context_error"], fill_value=0
    )
    status_summary = pd.DataFrame(
        {"status": status_counts.index, "count": status_counts.values}
    )
    status_summary["rate"] = status_summary["count"] / SAMPLE_SIZE
    status_summary.to_csv(STATUS_PATH, index=False, encoding="utf-8")

    confusion = pd.DataFrame(
        _confusion_rows("TF-IDF + régression logistique", y_true, classic_pred)
        + _confusion_rows("Qwen3 1.7B", y_true, llm_pred)
    )
    if int(confusion.groupby("system")[["predicted_0", "predicted_1", "predicted_invalid"]].sum().sum(axis=1).min()) != SAMPLE_SIZE:
        raise P10IntegrityError("Une matrice de confusion n'utilise pas les 100 documents.")
    confusion.to_csv(CONFUSION_PATH, index=False, encoding="utf-8")

    classic_correct = classic_pred == y_true
    llm_correct = llm_pred == y_true
    classic_only = int(np.sum(classic_correct & ~llm_correct))
    llm_only = int(np.sum(~classic_correct & llm_correct))
    both_correct = int(np.sum(classic_correct & llm_correct))
    both_incorrect = int(np.sum(~classic_correct & ~llm_correct))
    discordant = classic_only + llm_only
    mcnemar_p = float(binomtest(min(classic_only, llm_only), discordant, 0.5).pvalue) if discordant else 1.0
    paired = pd.DataFrame(
        [
            {
                "n": SAMPLE_SIZE,
                "both_correct": both_correct,
                "classic_only_correct": classic_only,
                "qwen_only_correct": llm_only,
                "both_incorrect": both_incorrect,
                "mcnemar_exact_pvalue": mcnemar_p,
            }
        ]
    )
    paired.to_csv(PAIRED_PATH, index=False, encoding="utf-8")

    first_attempt_latency = checkpoint.loc[attempted, "llm_duration_seconds"].dropna().astype(float)
    first_latency = float(first_attempt_latency.iloc[0]) if not first_attempt_latency.empty else None
    warm_latencies = first_attempt_latency.iloc[1:]
    reproducibility = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit_before_p10": _git_commit(),
        "sample_size": SAMPLE_SIZE,
        "sample_random_state": RANDOM_STATE,
        "sample_distribution": {
            "0_positif": int(np.sum(y_true == 0)),
            "1_negatif": int(np.sum(y_true == 1)),
        },
        "sample_ordered_fingerprint_sha256": prepared.sample_fingerprint,
        "historical_test_ordered_fingerprint_sha256": EXPECTED_TEST_FINGERPRINT,
        "prompt_sha256": _sha256_file(PROMPT_PATH),
        "split_artifact_sha256": _sha256_file(SPLIT_PATH),
        "predictions_artifact_sha256": _sha256_file(PREDICTIONS_PATH),
        "vectorizer_sha256": _sha256_file(VECTORIZER_PATH),
        "classifier_sha256": _sha256_file(CLASSIFIER_PATH),
        "model": DEFAULT_MODEL,
        "temperature": 0.3,
        "seed": 42,
        "top_p": 0.9,
        "top_k": 40,
        "num_ctx": 2048,
        "num_predict": 128,
        "timeout_seconds": 45.0,
        "generation_budget": SAMPLE_SIZE,
        "generation_attempts": attempt_count,
        "no_retry": True,
        "max_text_chars": prepared.max_text_chars,
        "context_limit_chars": MAX_CONTEXT_TEXT_CHARS,
        "texts_truncated": 0,
        "context_rejections": int((statuses == "context_error").sum()),
        "classifier_load_seconds": prepared.classifier_load_seconds,
        "first_classic_latency_seconds": float(checkpoint["classic_duration_seconds"].astype(float).iloc[0]),
        "warm_classic_median_seconds": float(checkpoint["classic_duration_seconds"].astype(float).iloc[1:].median()),
        "first_llm_latency_seconds": first_latency,
        "warm_llm_median_seconds": float(warm_latencies.median()) if not warm_latencies.empty else None,
        "python_version": sys.version.split()[0],
        "pandas_version": pd.__version__,
    }
    REPRODUCIBILITY_PATH.write_text(
        json.dumps(reproducibility, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    _create_figures(summary, confusion, checkpoint)
    _write_report(summary, status_summary, paired, reproducibility)
    return {
        "summary": summary,
        "class_metrics": class_metrics,
        "status": status_summary,
        "confusion": confusion,
        "paired": paired,
        "reproducibility": reproducibility,
    }


def _create_figures(
    summary: pd.DataFrame,
    confusion: pd.DataFrame,
    checkpoint: pd.DataFrame,
) -> None:
    common = summary[summary["scope"] == "common_sample_100"].copy()
    metric_names = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["Accuracy", "Précision macro", "Rappel macro", "F1 macro"]
    x = np.arange(len(labels))
    width = 0.34
    figure, axis = plt.subplots(figsize=(10.5, 5.4))
    colors = ("#1f8067", "#39799b")
    for index, (_, row) in enumerate(common.iterrows()):
        values = [float(row[name]) for name in metric_names]
        bars = axis.bar(x + (index - 0.5) * width, values, width, label=row["system"], color=colors[index])
        axis.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=3, fontsize=9)
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Score")
    axis.set_title("Comparaison sur le même échantillon stratifié de 100 textes")
    axis.legend(loc="lower left")
    axis.grid(axis="y", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(METRICS_FIGURE_PATH, dpi=220, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for axis, system in zip(axes, ("TF-IDF + régression logistique", "Qwen3 1.7B")):
        rows = confusion[confusion["system"] == system].sort_values("true_label")
        matrix = rows[["predicted_0", "predicted_1", "predicted_invalid"]].to_numpy(dtype=int)
        if system.startswith("TF-IDF"):
            matrix = matrix[:, :2]
            xlabels = ["Positif (0)", "Négatif (1)"]
        else:
            xlabels = ["Positif (0)", "Négatif (1)", "Invalide/erreur"]
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=xlabels,
            yticklabels=["Positif (0)", "Négatif (1)"],
            ax=axis,
        )
        axis.set_title(system)
        axis.set_xlabel("Classe prédite")
        axis.set_ylabel("Classe réelle")
        axis.tick_params(axis="x", labelrotation=18)
        axis.tick_params(axis="y", labelrotation=0)
    figure.suptitle("Matrices de confusion — échantillon commun (N=100)")
    figure.tight_layout()
    figure.savefig(CONFUSION_FIGURE_PATH, dpi=220, bbox_inches="tight")
    plt.close(figure)

    classic = checkpoint["classic_duration_seconds"].astype(float).to_numpy()
    llm = checkpoint["llm_duration_seconds"].dropna().astype(float).to_numpy()
    figure, axis = plt.subplots(figsize=(9.2, 5.2))
    values = [classic]
    labels_box = ["TF-IDF + LR"]
    if llm.size:
        values.append(llm)
        labels_box.append("Qwen3 1.7B")
    boxes = axis.boxplot(values, tick_labels=labels_box, patch_artist=True, showfliers=True)
    for patch, color in zip(boxes["boxes"], ("#1f8067", "#39799b")):
        patch.set_facecolor(color)
        patch.set_alpha(0.82)
    axis.set_yscale("log")
    axis.set_ylabel("Secondes par document — échelle logarithmique")
    axis.set_title("Distribution des temps d'inférence bout en bout")
    axis.grid(axis="y", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(LATENCY_FIGURE_PATH, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _write_report(
    summary: pd.DataFrame,
    status: pd.DataFrame,
    paired: pd.DataFrame,
    reproducibility: Mapping[str, Any],
) -> None:
    common = summary[summary["scope"] == "common_sample_100"].set_index("system")
    classic = common.loc["TF-IDF + régression logistique"]
    qwen = common.loc["Qwen3 1.7B"]
    status_lookup = status.set_index("status")["count"].to_dict()
    paired_row = paired.iloc[0]
    text = f"""# P10 — Comparaison TF-IDF + régression logistique et Qwen3 1.7B

> Étude expérimentale de concordance avec les labels du corpus. Convention interne : 0 = Positif, 1 = Négatif. Cette convention n'est ni une définition clinique vérifiée ni un diagnostic.

## Protocole

- Jeu de test historique : 5 594 textes.
- Échantillon commun : 100 textes, stratifié 51/49, `random_state=42`.
- Empreinte ordonnée : `{reproducibility['sample_ordered_fingerprint_sha256']}`.
- Classifieur classique réutilisé sans entraînement.
- Qwen3 1.7B local, température 0.3, une tentative par document, aucun retry.
- Textes tronqués : {reproducibility['texts_truncated']}.

## Résultats sur l'échantillon commun

| Système | N | Accuracy | Précision macro | Rappel macro | F1 macro |
|---|---:|---:|---:|---:|---:|
| TF-IDF + régression logistique | 100 | {classic['accuracy']:.4f} | {classic['precision_macro']:.4f} | {classic['recall_macro']:.4f} | {classic['f1_macro']:.4f} |
| Qwen3 1.7B | 100 | {qwen['accuracy']:.4f} | {qwen['precision_macro']:.4f} | {qwen['recall_macro']:.4f} | {qwen['f1_macro']:.4f} |

## Couverture Qwen

- Sorties valides : {status_lookup.get('valid', 0)}/100.
- Sorties JSON invalides : {status_lookup.get('invalid_output', 0)}/100.
- Erreurs techniques : {status_lookup.get('technical_error', 0)}/100.
- Rejets de contexte sans troncature : {status_lookup.get('context_error', 0)}/100.

Les sorties invalides et erreurs restent dans le dénominateur principal de 100.

## Comparaison appariée

- Corrects pour les deux : {int(paired_row['both_correct'])}.
- Correct uniquement pour le classique : {int(paired_row['classic_only_correct'])}.
- Correct uniquement pour Qwen : {int(paired_row['qwen_only_correct'])}.
- Incorrects pour les deux : {int(paired_row['both_incorrect'])}.
- Test exact de McNemar : p = {paired_row['mcnemar_exact_pvalue']:.6f}.

## Latences

- Classique, médiane par document : {classic['median_latency_seconds']:.6f} s.
- Première inférence classique (initialisation linguistique) : {reproducibility['first_classic_latency_seconds']:.6f} s.
- Médiane classique après la première inférence : {reproducibility['warm_classic_median_seconds']:.6f} s.
- Qwen, médiane par tentative mesurée : {qwen['median_latency_seconds']:.3f} s.
- Première requête Qwen : {reproducibility['first_llm_latency_seconds'] if reproducibility['first_llm_latency_seconds'] is not None else 'N/D'} s.
- Médiane Qwen après la première requête : {reproducibility['warm_llm_median_seconds'] if reproducibility['warm_llm_median_seconds'] is not None else 'N/D'} s.

Les architectures et coûts de chargement diffèrent ; ces latences décrivent uniquement cette exécution locale.

## Résultats historiques séparés

Le meilleur modèle historique atteint 0,9146 d'accuracy et 0,9145 de F1 macro sur les 5 594 textes. Ces valeurs ne partagent pas le même dénominateur que la comparaison commune sur 100 textes.

## Limites

- provenance, annotation et définition officielle des labels incomplètement documentées ;
- définition du prompt opérationnelle au projet ;
- un seul échantillon de 100 textes ;
- une seule tentative Qwen par texte ;
- résultats non cliniques et non généralisables à une personne ;
- comparaison de latence dépendante du matériel et de l'état chaud/froid du modèle.
"""
    REPORT_PATH.write_text(text, encoding="utf-8")


def command_prepare() -> int:
    prepared = prepare_experiment()
    distribution = prepared.sample["y_vrai"].value_counts().sort_index().to_dict()
    print("Manifeste P10 prêt")
    print(f"Taille : {len(prepared.sample)}")
    print(f"Stratification : classe 0 = {distribution[0]}, classe 1 = {distribution[1]}")
    print(f"Empreinte : {prepared.sample_fingerprint}")
    print("Prédictions classiques reproduites : 100/100")
    print(f"Longueur maximale : {prepared.max_text_chars} caractères")
    print(f"Rejets de contexte prévus : {prepared.context_rejections}")
    return 0


def command_run() -> int:
    prepared = prepare_experiment()
    health = check_ollama_health(timeout_seconds=2.0)
    if not health.ready:
        raise P10IncompleteError(
            f"Ollama n'est pas prêt avant l'expérience ({health.error_code or 'configuration'})."
        )
    checkpoint = run_llm_evaluation(prepared)
    outputs = build_aggregate_outputs(prepared, checkpoint)
    summary = outputs["summary"]
    print("Expérience P10 terminée sans relance")
    print(summary.to_string(index=False))
    return 0


def command_summarize() -> int:
    prepared = prepare_experiment()
    checkpoint = _load_or_create_checkpoint(prepared)
    outputs = build_aggregate_outputs(prepared, checkpoint)
    print("Agrégats P10 reconstruits sans appel Ollama")
    print(outputs["summary"].to_string(index=False))
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Comparaison expérimentale P10 locale.")
    parser.add_argument("command", choices=("prepare", "run", "summarize"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_args(argv)
    try:
        if arguments.command == "prepare":
            return command_prepare()
        if arguments.command == "run":
            return command_run()
        return command_summarize()
    except P10Error as exc:
        print(f"P10 interrompue : {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
