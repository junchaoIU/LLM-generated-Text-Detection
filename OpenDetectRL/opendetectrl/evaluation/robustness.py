"""Detector x Attack robustness matrix evaluation.

This is the core differentiator of OpenDetectRL: measure how well each
detector withstands each attack and present the result as a
**detector x attack matrix** of metrics.

For every detector we report, per attack (plus an unattacked ``"none"``
baseline column):

- ranking metrics: ``roc_auc`` / ``avg_precision`` / ``tpr_at_fpr``;
- ``auroc_drop``: baseline AUROC minus attacked AUROC (higher = the
  detector is more vulnerable to this attack);
- ``asr`` (attack success rate): among AI texts correctly flagged as AI
  before the attack, the fraction flipped to "human" after the attack
  (higher = stronger attack).

Attacked texts are computed **once per attack** and shared across all
detectors, so an ``N detectors x M attacks`` matrix costs ``M`` attack
passes and ``N x (M + 1)`` scoring passes.

Example::

    from opendetectrl.evaluation import evaluate_robustness

    matrix = evaluate_robustness(
        detectors=["fast_detect_gpt", "roberta_openai"],
        attackers=["char_typo", "dipper_paraphrase"],
        test_texts=texts, test_labels=labels,
        train_texts=tr_texts, train_labels=tr_labels,   # optional calibration
    )
    print(matrix.render_markdown())
    matrix.save("robustness.json")
"""
import json
import time
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from opendetectrl.attacks.base import BaseAttacker
from opendetectrl.core.base import BaseDetector
from opendetectrl.core.registry import load_attack, load_detector
from opendetectrl.evaluation.evaluator import calibrate_threshold, compute_metrics

#: Key of the unattacked baseline column in every result row.
BASELINE_KEY = "none"


def _resolve_components(
    items,
    loader,
    kwargs_map: Optional[Mapping[str, dict]],
    kind: str,
    on_error: str = "continue",
) -> Tuple[List[Tuple[str, object]], Dict[str, str]]:
    """Normalize user input into ``(resolved, errors)``.

    Accepts a mapping ``{name: instance}`` or a sequence of registered
    names / pre-built instances. ``kwargs_map[name]`` is forwarded to the
    factory when instantiating by name. Under ``on_error="continue"`` a
    name that fails to instantiate is collected into ``errors`` instead of
    aborting the whole matrix.
    """
    if isinstance(items, Mapping):
        return [(str(k), v) for k, v in items.items()], {}
    resolved: List[Tuple[str, object]] = []
    errors: Dict[str, str] = {}
    for item in items:
        if isinstance(item, str):
            kwargs = dict((kwargs_map or {}).get(item, {}))
            try:
                resolved.append((item, loader(item, **kwargs)))
            except Exception as e:
                if on_error == "raise":
                    raise
                errors[item] = f"{type(e).__name__}: {e}"
        elif isinstance(item, (BaseDetector, BaseAttacker)):
            resolved.append((type(item).__name__, item))
        else:
            raise TypeError(
                f"Invalid {kind} entry: {item!r} "
                f"(expect a registered name or an instance)"
            )
    return resolved, errors


class RobustnessMatrix:
    """Result of :func:`evaluate_robustness` — a detector x attack matrix.

    ``results[detector_name][attack_name]`` is a per-cell dict with the
    metrics listed in the module docstring, or
    ``{"status": "fail", "error": ...}`` when that cell could not be
    computed (see ``on_error="continue"``).
    """

    def __init__(
        self,
        results: Dict[str, Dict[str, dict]],
        calibrate_method: Optional[str] = None,
        target_fpr: float = 0.01,
        attack_human_too: bool = False,
    ):
        self.results = results
        self.calibrate_method = calibrate_method
        self.target_fpr = target_fpr
        self.attack_human_too = attack_human_too

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    @property
    def detectors(self) -> List[str]:
        return list(self.results.keys())

    @property
    def attacks(self) -> List[str]:
        for row in self.results.values():
            return [k for k in row.keys() if k != BASELINE_KEY]
        return []

    def baseline(self, detector: str) -> Optional[dict]:
        """The unattacked (``"none"``) cell of a detector."""
        return self.results.get(detector, {}).get(BASELINE_KEY)

    def mean_auroc_drop(self, detector: str) -> Optional[float]:
        """Mean AUROC drop across all successful attacks on ``detector``."""
        drops = [
            c["auroc_drop"]
            for k, c in self.results.get(detector, {}).items()
            if k != BASELINE_KEY and c.get("status") == "pass"
            and c.get("auroc_drop") is not None
        ]
        return float(np.mean(drops)) if drops else None

    def most_effective_attack(self, detector: str) -> Optional[Tuple[str, float]]:
        """``(attack, auroc_drop)`` that hurts ``detector`` the most."""
        best = None
        for k, c in self.results.get(detector, {}).items():
            if (k == BASELINE_KEY or c.get("status") != "pass"
                    or c.get("auroc_drop") is None):
                continue
            if best is None or c["auroc_drop"] > best[1]:
                best = (k, c["auroc_drop"])
        return best

    # ------------------------------------------------------------------
    # Serialization / reporting
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "calibrate_method": self.calibrate_method,
            "target_fpr": self.target_fpr,
            "attack_human_too": self.attack_human_too,
            "baseline_key": BASELINE_KEY,
            "results": self.results,
        }

    def save(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return path

    def render_markdown(self) -> str:
        """Human-readable report: an AUROC matrix and an ASR matrix."""
        lines = [
            "# Detector x Attack Robustness Matrix",
            "",
            f"- Calibration: {self.calibrate_method or 'fixed threshold'}",
            f"- Target FPR: {self.target_fpr}",
            f"- Attacked population: "
            f"{'all texts' if self.attack_human_too else 'AI texts only'}",
            "",
        ]
        def format_metric(value, spec=".3f"):
            return format(value, spec) if value is not None and np.isfinite(value) else "N/A"

        attacks = self.attacks
        if not attacks:
            lines.append("(no attacks evaluated)")
            return "\n".join(lines)

        # ---- AUROC matrix ------------------------------------------------
        lines += [
            "## AUROC (higher = better detection)",
            "",
            "| Detector | none | " + " | ".join(attacks) + " |",
            "|" + "---|" * (len(attacks) + 2),
        ]
        for det, row in self.results.items():
            base = row.get(BASELINE_KEY, {})
            cells = [
                format_metric(base.get("roc_auc")) if base.get("status") == "pass" else "FAIL"
            ]
            for atk in attacks:
                c = row.get(atk, {})
                if c.get("status") == "pass":
                    cells.append(
                        f"{format_metric(c.get('roc_auc'))} "
                        f"(Δ{format_metric(c.get('auroc_drop'), '+.3f')})"
                    )
                else:
                    cells.append("FAIL")
            lines.append(f"| {det} | " + " | ".join(cells) + " |")

        # ---- ASR matrix --------------------------------------------------
        lines += [
            "",
            "## ASR — attack success rate (higher = stronger attack)",
            "",
            "| Detector | " + " | ".join(attacks) + " |",
            "|" + "---|" * (len(attacks) + 1),
        ]
        for det, row in self.results.items():
            cells = []
            for atk in attacks:
                c = row.get(atk, {})
                cells.append(format_metric(c.get("asr")) if c.get("status") == "pass" else "FAIL")
            lines.append(f"| {det} | " + " | ".join(cells) + " |")
        return "\n".join(lines)


def _attack_success_rate(
    base_scores: np.ndarray, atk_scores: np.ndarray, labels: np.ndarray, thr: float
) -> Optional[float]:
    """Fraction of correctly-flagged AI texts flipped to "human" by the attack."""
    valid = np.isfinite(base_scores) & np.isfinite(atk_scores)
    ai_correct = valid & (labels == 1) & (base_scores > thr)
    n = int(ai_correct.sum())
    if n == 0:
        return None
    flipped = (base_scores[ai_correct] > thr) & (atk_scores[ai_correct] <= thr)
    return float(flipped.sum() / n)


def evaluate_robustness(
    detectors,
    attackers,
    test_texts: Sequence[str],
    test_labels: Sequence[int],
    train_texts: Optional[Sequence[str]] = None,
    train_labels: Optional[Sequence[int]] = None,
    detector_kwargs: Optional[Mapping[str, dict]] = None,
    attacker_kwargs: Optional[Mapping[str, dict]] = None,
    threshold: float = 0.5,
    calibrate_method: str = "youden",
    target_fpr: float = 0.01,
    attack_human_too: bool = False,
    on_error: str = "continue",
    verbose: bool = True,
) -> RobustnessMatrix:
    """Evaluate a detector x attack matrix and return a :class:`RobustnessMatrix`.

    Args:
        detectors: Registered detector names, pre-built ``BaseDetector``
            instances, or a ``{name: instance}`` mapping.
        attackers: Same for attackers (``BaseAttacker``).
        test_texts / test_labels: Evaluation data (1 = AI, 0 = human).
        train_texts / train_labels: Optional calibration data. When given,
            each detector's threshold is calibrated with
            ``calibrate_method``; otherwise the fixed ``threshold`` is used.
        detector_kwargs / attacker_kwargs: ``{name: constructor_kwargs}``
            applied when instantiating components by registered name.
        threshold: Fixed decision threshold when no train data is given.
        calibrate_method: ``"youden"`` (default) / ``"f1"`` / ``"eer"`` /
            ``"fpr_X.X"`` (e.g. ``"fpr_0.1"`` for FPR <= 10%).
        target_fpr: FPR level of the ``tpr_at_fpr`` metric.
        attack_human_too: By default only AI texts are attacked (standard
            adversarial-eval protocol: human texts carry no incentive to
            evade). Set ``True`` to perturb every test text.
        on_error: ``"continue"`` records failed cells and moves on;
            ``"raise"`` propagates the first exception.
        verbose: Print progress lines.

    Returns:
        A :class:`RobustnessMatrix` with per-cell metrics; see the module
        docstring for the cell schema.
    """
    if on_error not in ("continue", "raise"):
        raise ValueError(f"on_error must be 'continue' or 'raise', got {on_error!r}")

    test_texts = [str(t) for t in test_texts]
    test_labels_arr = np.asarray(test_labels, dtype=int)

    # ---- Resolve components -------------------------------------------
    det_entries, det_errors = _resolve_components(
        detectors, load_detector, detector_kwargs, "detector", on_error=on_error
    )
    atk_entries, _ = _resolve_components(
        attackers, load_attack, attacker_kwargs, "attacker", on_error=on_error
    )
    # A detector that failed to instantiate gets a full row of failures.
    results: Dict[str, Dict[str, dict]] = {}
    for det_name, err in det_errors.items():
        results[det_name] = {
            BASELINE_KEY: {"status": "fail", "error": f"init: {err}"}
        }
        if verbose:
            print(f"[{det_name}] FAIL to instantiate: {err}")

    # ---- Run every attack once (shared across detectors) ---------------
    target_idx = (
        list(range(len(test_texts)))
        if attack_human_too
        else [i for i, l in enumerate(test_labels_arr) if l == 1]
    )
    texts_by_attack: Dict[str, Optional[List[str]]] = {BASELINE_KEY: list(test_texts)}
    attack_errors: Dict[str, str] = {}
    for atk_name, attacker in atk_entries:
        t0 = time.time()
        try:
            attacked = list(test_texts)
            perturbed = attacker.attack([test_texts[i] for i in target_idx])
            if len(perturbed) != len(target_idx):
                raise ValueError(
                    f"attacker returned {len(perturbed)} texts "
                    f"for {len(target_idx)} inputs"
                )
            for i, t in zip(target_idx, perturbed):
                attacked[i] = str(t)
            texts_by_attack[atk_name] = attacked
            if verbose:
                n_changed = sum(
                    1 for i in target_idx if attacked[i] != test_texts[i]
                )
                print(
                    f"[attack] {atk_name}: {n_changed}/{len(target_idx)} texts "
                    f"perturbed ({time.time() - t0:.1f}s)"
                )
        except Exception as e:
            if on_error == "raise":
                raise
            attack_errors[atk_name] = f"{type(e).__name__}: {e}"
            texts_by_attack[atk_name] = None
            if verbose:
                print(f"[attack] {atk_name}: FAIL  {attack_errors[atk_name]}")

    # ---- Per detector: calibrate once, score every column --------------
    for det_name, detector in det_entries:
        row: Dict[str, dict] = {}
        results[det_name] = row
        try:
            if train_texts is not None:
                train_scores = np.asarray(detector.score(train_texts), dtype=float)
                thr = calibrate_threshold(
                    train_scores, np.asarray(train_labels, dtype=int),
                    method=calibrate_method,
                )
                fpr_thr = calibrate_threshold(
                    train_scores, train_labels, method=f"fpr_{target_fpr}"
                )
                n_train_filtered = int((~np.isfinite(train_scores)).sum())
            else:
                thr = float(threshold)
                fpr_thr = None
                n_train_filtered = 0
            detector.threshold = thr
        except Exception as e:
            if on_error == "raise":
                raise
            row[BASELINE_KEY] = {
                "status": "fail",
                "error": f"calibration: {type(e).__name__}: {e}",
            }
            for atk_name in texts_by_attack:
                if atk_name != BASELINE_KEY:
                    row[atk_name] = {"status": "fail", "error": "calibration failed"}
            continue

        base_scores: Optional[np.ndarray] = None
        for atk_name, texts in texts_by_attack.items():
            if texts is None:  # attack itself failed
                row[atk_name] = {
                    "status": "fail",
                    "error": f"attack: {attack_errors.get(atk_name, 'failed')}",
                }
                continue
            t0 = time.time()
            try:
                scores = np.asarray(detector.score(texts), dtype=float)
                metrics = compute_metrics(
                    test_labels_arr, scores, threshold=thr, target_fpr=target_fpr,
                    fpr_threshold=fpr_thr,
                )
                cell = {
                    "status": "pass",
                    "threshold": thr,
                    "fpr_threshold": fpr_thr,
                    "n_train_filtered": n_train_filtered,
                    "n_input": metrics["n_input"],
                    "n_valid": metrics["n_valid"],
                    "n_filtered": metrics["n_filtered"],
                    "n_nan": metrics["n_nan"],
                    "n_inf": metrics["n_inf"],
                    "roc_auc": metrics.get("roc_auc"),
                    "avg_precision": metrics.get("avg_precision"),
                    "accuracy": metrics.get("accuracy"),
                    "f1": metrics.get("f1"),
                    f"tpr_at_fpr_{target_fpr}": metrics.get(f"tpr_at_fpr_{target_fpr}"),
                    f"f1_at_fpr_{target_fpr}": metrics.get(f"f1_at_fpr_{target_fpr}"),
                    f"actual_fpr_at_target_{target_fpr}": metrics.get(f"actual_fpr_at_target_{target_fpr}"),
                    "runtime": {"batch_size": detector.batch_size, "seed": detector.seed,
                                "max_attempts": detector.max_attempts},
                    "elapsed_sec": round(time.time() - t0, 2),
                }
                if atk_name == BASELINE_KEY:
                    base_scores = scores
                elif base_scores is not None:
                    cell["asr"] = _attack_success_rate(
                        base_scores, scores, test_labels_arr, thr
                    )
                    # ΔAUROC 在两次打分都有效的相同样本上比较。
                    paired = np.isfinite(base_scores) & np.isfinite(scores)
                    if paired.any() and len(np.unique(test_labels_arr[paired])) > 1:
                        base_auc = compute_metrics(
                            test_labels_arr[paired], base_scores[paired], threshold=thr
                        )["roc_auc"]
                        atk_auc = compute_metrics(
                            test_labels_arr[paired], scores[paired], threshold=thr
                        )["roc_auc"]
                        cell["auroc_drop"] = float(base_auc - atk_auc)
                row[atk_name] = cell
                if verbose:
                    extra = (
                        f"  ASR={cell.get('asr'):.3f}  ΔAUROC={cell.get('auroc_drop'):+.3f}"
                        if (atk_name != BASELINE_KEY and cell.get("asr") is not None
                            and cell.get("auroc_drop") is not None)
                        else ""
                    )
                    auc = cell.get("roc_auc")
                    print(
                        f"[{det_name} x {atk_name}] AUROC="
                        f"{auc:.3f}{extra} ({cell['elapsed_sec']}s)"
                        if auc is not None
                        else f"[{det_name} x {atk_name}] done ({cell['elapsed_sec']}s)"
                    )
            except Exception as e:
                if on_error == "raise":
                    raise
                row[atk_name] = {
                    "status": "fail",
                    "error": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}",
                }
                if verbose:
                    print(f"[{det_name} x {atk_name}] FAIL  {row[atk_name]['error']}")

    return RobustnessMatrix(
        results,
        calibrate_method=calibrate_method if train_texts is not None else None,
        target_fpr=target_fpr,
        attack_human_too=attack_human_too,
    )
