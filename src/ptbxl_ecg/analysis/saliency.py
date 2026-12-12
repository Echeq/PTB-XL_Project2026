"""1D saliency maps: Grad-CAM with a sliding-window occlusion fallback.

Purpose
-------
Explain *where in time and on which leads* the trained model looked when it
scored a class, for the misclassified case studies and one correctly
classified control. The maps are overlaid on the 12-lead signal and saved
under ``runs/<run>/errors/saliency/`` (a new subdirectory; existing error
artifacts are never overwritten).

Methods
-------
``gradcam_1d``
    Grad-CAM (Selvaraju et al., 2017) adapted to 1D signals. A forward hook
    captures the activations ``A`` (channels ``C``, time ``T'``) of the final
    conv block; one backward pass gives ``dA = d y_c / dA``.

    Exact reduction used:

    1. channel weights ``alpha_c = mean over T' of dA`` (global-average
       pooling of the gradients along time, as in the paper);
    2. temporal map ``CAM[t'] = ReLU(sum_c alpha_c * A[c, t'])``;
    3. upsample ``CAM`` linearly from ``T'`` to the input resolution ``T``;
    4. per-lead modulation (optional, on by default): Grad-CAM alone is a
       single temporal curve because lead information is mixed at the first
       convolution. Each lead row is therefore weighted by the per-lead mean
       absolute input gradient ``g_l = mean_t |d y_c / d x[l, t]|``, rescaled
       to ``max(g) = 1``, so the final map is
       ``S[l, t] = CAM_up[t] * g_l``, normalised to ``[0, 1]``.
       With ``per_lead_modulation=False`` every lead row is the identical
       Grad-CAM curve.
    5. final normalisation: divide by the maximum of the whole map.

``occlusion_saliency``
    Sliding-window occlusion sanity check: zero a window (0.0 is the per-lead
    mean in normalised space) on one lead at a time and record the drop of the
    target class probability. This is O(n_leads * n_windows) forward passes
    and is therefore only run for a couple of cases; windows are batched per
    lead to keep it tolerable on CPU.

Caveat
------
Saliency is suggestive, not causal: it shows which inputs the model *used*,
not which clinical features caused the label.

Everything here runs on CPU, in ``model.eval()``, one record at a time; the
only gradient pass is inside ``gradcam_1d`` (occlusion uses ``no_grad``).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from ..core.config import Config  # noqa: E402
from ..core.constants import LEADS, SAMPLING_RATE_HZ  # noqa: E402
from ..core.logging import setup_logging  # noqa: E402
from ..data.cache import load_norm_stats, load_split  # noqa: E402
from ..domain.labels import LABELS  # noqa: E402
from ..models.registry import build_model  # noqa: E402

log = setup_logging()

#: Shown on every figure and in the summary: saliency must not be read as
#: causal evidence.
CAVEAT = "Saliency is suggestive, not causal."

#: Deterministic control-case rule, also embedded in the figure caption.
CONTROL_RULE = (
    "control = first test record (preds_test.csv order) whose per-class "
    "predictions at the tuned thresholds match the ground truth exactly"
)

DEFAULT_OCCLUSION_WINDOW = 50  # samples (0.5 s at 100 Hz)
DEFAULT_OCCLUSION_STRIDE = 25  # samples


# ---------------------------------------------------------------------------
# Model and target layer helpers
# ---------------------------------------------------------------------------


def find_target_layer(model: nn.Module) -> nn.Module:
    """Return the Grad-CAM target: the final conv block of the network.

    For :class:`~ptbxl_ecg.models.resnet1d.ResNet1D` this is the last stage
    (``model.stages[-1]``); for any other architecture the last
    :class:`~torch.nn.Conv1d` found by module traversal is used, so the model
    file itself never has to be modified.
    """
    stages = getattr(model, "stages", None)
    if stages is not None and len(stages) > 0:
        return stages[-1]
    convs = [module for module in model.modules() if isinstance(module, nn.Conv1d)]
    if not convs:
        raise ValueError("model has no Conv1d module to attach Grad-CAM to")
    return convs[-1]


def load_run_model(run_dir: str | Path) -> tuple[nn.Module, Config]:
    """Build the model from the run's ``config.yaml`` and load ``best.pt``."""
    run_dir = Path(run_dir)
    cfg = Config.load(run_dir / "config.yaml")
    model = build_model(cfg)
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return model, cfg


# ---------------------------------------------------------------------------
# Saliency methods
# ---------------------------------------------------------------------------


def _as_batch(x: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Coerce a record to a ``(1, 12, T)`` float32 tensor."""
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(np.asarray(x, dtype=np.float32))
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if x.ndim != 3:
        raise ValueError(f"expected (12, T) or (1, 12, T), got {tuple(x.shape)}")
    return x.detach().float()


def gradcam_1d(
    model: nn.Module,
    x: np.ndarray | torch.Tensor,
    target_class: int,
    target_layer: nn.Module | None = None,
    per_lead_modulation: bool = True,
) -> np.ndarray:
    """Grad-CAM importance map for one record, shaped ``(n_leads, T)``.

    Parameters
    ----------
    model:
        Classifier in eval mode (logits output, no sigmoid).
    x:
        One record, ``(12, T)`` or ``(1, 12, T)``, already normalised the way
        the model was trained (see :mod:`ptbxl_ecg.data.preprocessing`).
    target_class:
        Index into the logit dimension.
    target_layer:
        Module whose activations feed the head; defaults to
        :func:`find_target_layer`.
    per_lead_modulation:
        Weight each lead row by its normalised mean absolute input gradient
        (see module docstring). ``False`` broadcasts the identical Grad-CAM
        curve to all leads.

    Returns
    -------
    np.ndarray
        Float32 map in ``[0, 1]`` with shape ``(12, T)``.
    """
    model.eval()
    batch = _as_batch(x)
    _, _, n_samples = batch.shape
    layer = target_layer if target_layer is not None else find_target_layer(model)

    captured: dict[str, torch.Tensor] = {}

    def hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
        captured["act"] = output

    handle = layer.register_forward_hook(hook)
    try:
        batch = batch.requires_grad_(True)
        logits = model(batch)
        score = logits[0, int(target_class)]
        inputs = [captured["act"], batch] if per_lead_modulation else [captured["act"]]
        grads = torch.autograd.grad(score, inputs)
        d_act = grads[0][0]  # (C, T')
        alpha = d_act.mean(dim=-1)  # (C,)  GAP of gradients along time
        cam = torch.relu((alpha[:, None] * captured["act"][0]).sum(dim=0))  # (T',)
        cam_up = F.interpolate(
            cam[None, None], size=n_samples, mode="linear", align_corners=False
        )[0, 0]
        if per_lead_modulation:
            lead_weight = grads[1][0].abs().mean(dim=-1)  # (12,)
            lead_weight = lead_weight / (lead_weight.max() + 1e-12)
            saliency = cam_up[None, :] * lead_weight[:, None]
        else:
            saliency = cam_up[None, :].expand(len(LEADS), -1)
        saliency = saliency / (saliency.max() + 1e-12)
        return saliency.detach().cpu().numpy().astype(np.float32)
    finally:
        handle.remove()


@torch.no_grad()
def occlusion_saliency(
    model: nn.Module,
    x: np.ndarray | torch.Tensor,
    target_class: int,
    window: int = DEFAULT_OCCLUSION_WINDOW,
    stride: int = DEFAULT_OCCLUSION_STRIDE,
    baseline: float = 0.0,
) -> np.ndarray:
    """Sliding-window occlusion map, shaped ``(n_leads, T)``.

    For every lead and every window position, the window is replaced by
    ``baseline`` (0.0 = per-lead mean in normalised space) and the drop of the
    target class probability is accumulated over the covered samples,
    weighted by window coverage. Overlapping windows therefore average out.

    This needs ``n_leads`` *batched* forward passes (all windows of one lead
    in one batch) and is slow relative to Grad-CAM; use it as a sanity check
    on a few cases only.
    """
    model.eval()
    batch = _as_batch(x)
    if window <= 0 or stride <= 0 or window > batch.shape[-1]:
        raise ValueError(f"invalid window={window}, stride={stride}")
    starts = list(range(0, batch.shape[-1] - window + 1, stride))

    base_prob = torch.sigmoid(model(batch)[0, int(target_class)]).item()
    n_leads, n_samples = batch.shape[1], batch.shape[-1]
    accumulated = np.zeros((n_leads, n_samples), dtype=np.float64)
    coverage = np.zeros((n_leads, n_samples), dtype=np.float64)

    for lead in range(n_leads):
        occluded = batch.repeat(len(starts), 1, 1)
        for index, start in enumerate(starts):
            occluded[index, lead, start : start + window] = baseline
        probs = torch.sigmoid(model(occluded)[:, int(target_class)])
        for index, start in enumerate(starts):
            drop = float(np.clip(base_prob - probs[index].item(), 0.0, None))
            accumulated[lead, start : start + window] += drop
            coverage[lead, start : start + window] += 1.0

    covered = coverage > 0
    saliency = np.zeros_like(accumulated)
    saliency[covered] = accumulated[covered] / coverage[covered]
    maximum = saliency.max()
    if maximum > 0:
        saliency /= maximum
    return saliency.astype(np.float32)


# ---------------------------------------------------------------------------
# Case selection and data loading
# ---------------------------------------------------------------------------


def select_control_case(preds: pd.DataFrame) -> int:
    """First test record whose predictions match the truth exactly.

    Deterministic rule: scan ``preds_test.csv`` in file order and return the
    ``ecg_id`` of the first record where every class prediction at the tuned
    validation thresholds equals the ground-truth label. Stating the rule in
    the caption avoids any suspicion of cherry-picking the control.
    """
    correct = preds["y_pred_NORM"] == preds["y_true_NORM"]
    for label in LABELS[1:]:
        correct &= preds[f"y_pred_{label}"] == preds[f"y_true_{label}"]
    hits = preds.loc[correct]
    if hits.empty:
        raise ValueError("no fully correct record found in the test predictions")
    return int(hits["ecg_id"].iloc[0])


def load_case_signal(run_dir: str | Path, ecg_id: int, split: str = "test") -> np.ndarray:
    """One normalised record ``(12, T)`` from the processed cache.

    Reuses the memory-mapped cache and the train-only ``norm_stats.json``; no
    WFDB file is re-read. Normalisation matches :class:`~ptbxl_ecg.data
    .dataset.ECGDataset` exactly.
    """
    run_dir = Path(run_dir)
    cfg = Config.load(run_dir / "config.yaml")
    processed = Path(cfg.get("paths.processed_dir"))
    x, _, meta = load_split(processed, split)
    matches = np.flatnonzero(meta["ecg_id"].to_numpy() == int(ecg_id))
    if len(matches) == 0:
        raise KeyError(f"ecg_id {ecg_id} not in the {split} cache")
    signal = np.asarray(x[int(matches[0])], dtype=np.float32)  # (12, T)
    mean, std = load_norm_stats(processed)
    return (signal - mean[:, None]) / std[:, None]


def _probabilities(preds: pd.DataFrame, ecg_id: int) -> np.ndarray:
    row = preds.loc[preds["ecg_id"] == int(ecg_id)]
    if row.empty:
        raise KeyError(f"ecg_id {ecg_id} not in the run's predictions")
    row = row.iloc[0]
    return np.array([float(row[f"y_prob_{label}"]) for label in LABELS])


def _first_false_negative(preds: pd.DataFrame, ecg_id: int) -> str | None:
    row = preds.loc[preds["ecg_id"] == int(ecg_id)].iloc[0]
    for label in LABELS:
        if int(row[f"y_true_{label}"]) == 1 and int(row[f"y_pred_{label}"]) == 0:
            return label
    return None


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_saliency_overlay(
    signal: np.ndarray,
    saliency: np.ndarray,
    title: str,
    path: str | Path,
    sampling_rate: float = SAMPLING_RATE_HZ,
    footnote: str = CAVEAT,
    fontsize_scale: float = 1.0,
    figsize: tuple[float, float] = (11, 7),
    dpi: int = 170,
) -> Path:
    """Overlay a ``(12, T)`` saliency map on the 12-lead signal.

    Layout follows the 12-lead case plots of :mod:`ptbxl_ecg.analysis.errors`
    (6 rows x 2 columns). Per lead, the importance curve is drawn as a
    horizontal colour strip behind the trace (bright = high importance).
    ``fontsize_scale``/``figsize``/``dpi`` let a paper variant be re-rendered
    with larger text; the defaults reproduce the original figures.
    """
    signal = np.asarray(signal, dtype=np.float32)
    saliency = np.clip(np.asarray(saliency, dtype=np.float32), 0.0, 1.0)
    if signal.shape != saliency.shape:
        raise ValueError(f"signal {signal.shape} and saliency {saliency.shape} differ")

    seconds = np.arange(signal.shape[1]) / float(sampling_rate)
    fig, axes = plt.subplots(6, 2, figsize=figsize, sharex=True)
    for index, lead in enumerate(LEADS):
        trace = signal[index]
        axis = axes[index % 6, index // 6]
        margin = 0.12 * float(np.nanmax(np.abs(trace)) + 1e-6)
        low, high = float(trace.min()) - margin, float(trace.max()) + margin
        strip = saliency[index][None, :]
        # Per-pixel alpha keeps unimportant background nearly transparent so
        # the trace stays readable; bright bands mark high importance.
        axis.imshow(
            strip,
            extent=(seconds[0], seconds[-1], low, high),
            aspect="auto",
            cmap="hot",
            alpha=0.05 + 0.70 * strip,
            interpolation="nearest",
            vmin=0.0,
            vmax=1.0,
            origin="lower",
        )
        axis.plot(seconds, trace, linewidth=0.8, color="C0", zorder=3)
        axis.set_ylabel(lead, fontsize=8 * fontsize_scale, rotation=0, labelpad=12)
        axis.tick_params(labelsize=7 * fontsize_scale)
        axis.grid(alpha=0.2, zorder=4)
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=10 * fontsize_scale)
    fig.text(0.01, 0.01, footnote, fontsize=8 * fontsize_scale, style="italic", ha="left")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def _case_title(
    kind: str,
    ecg_id: int,
    true_labels: str,
    pred_labels: str,
    target_label: str,
    target_kind: str,
    method: str,
) -> str:
    marker = CONTROL_RULE if kind == "control" else ""
    return (
        f"{method} | {kind} ecg_id {int(ecg_id)} | target class {target_label} "
        f"({target_kind}) | true: {true_labels or 'none'} | "
        f"predicted: {pred_labels or 'none'}"
        + (f" | {marker}" if marker else "")
    )


def _case_flags(preds: pd.DataFrame, ecg_id: int) -> tuple[str, str]:
    row = preds.loc[preds["ecg_id"] == int(ecg_id)].iloc[0]
    truth = ", ".join(label for label in LABELS if int(row[f"y_true_{label}"]))
    predicted = ", ".join(label for label in LABELS if int(row[f"y_pred_{label}"]))
    return truth, predicted


# ---------------------------------------------------------------------------
# Batch figure generation for the error-analysis cases
# ---------------------------------------------------------------------------


def generate_saliency_figures(
    run_dir: str | Path,
    n_occlusion_cases: int = 3,
    split: str = "test",
) -> dict[str, object]:
    """Write Grad-CAM (and a few occlusion) figures for the analysed cases.

    Cases come from ``errors/summary.json`` (the >=5 misclassified records
    selected deterministically by :func:`ptbxl_ecg.analysis.errors
    .analyze_errors`) plus one control chosen by :func:`select_control_case`.
    Figures land in ``<run>/errors/saliency/`` and a ``saliency_summary.json``
    records the case ids, the control rule and the caveat. Existing files are
    never overwritten or removed.
    """
    run_dir = Path(run_dir)
    out_dir = run_dir / "errors" / "saliency"
    out_dir.mkdir(parents=True, exist_ok=True)

    model, _cfg = load_run_model(run_dir)
    thresholds = np.asarray(
        json.loads((run_dir / "thresholds.json").read_text(encoding="utf-8"))["thresholds"]
    )
    preds = pd.read_csv(run_dir / "preds_test.csv")
    misclassified = [
        int(value)
        for value in json.loads(
            (run_dir / "errors" / "summary.json").read_text(encoding="utf-8")
        )["selected_cases"]
    ]
    control_id = select_control_case(preds)

    cases: list[tuple[int, str]] = [(ecg_id, "misclassified") for ecg_id in misclassified]
    cases.append((control_id, "control"))

    figures: list[str] = []
    per_case: dict[str, object] = {}
    occlusion_done = 0

    for ecg_id, kind in cases:
        signal = load_case_signal(run_dir, ecg_id, split=split)
        probabilities = _probabilities(preds, ecg_id)
        truth, predicted = _case_flags(preds, ecg_id)
        top_label = LABELS[int(np.argmax(probabilities))]

        targets: list[tuple[str, str]] = [("top", top_label)]
        false_negative = _first_false_negative(preds, ecg_id)
        if false_negative is not None:
            targets.append(("fn", false_negative))

        case_files: dict[str, object] = {"kind": kind, "targets": []}
        for target_kind, target_label in targets:
            class_index = LABELS.index(target_label)
            tag = "top" if target_kind == "top" else f"fn_{target_label}"
            prefix = "gradcam_control" if kind == "control" else "gradcam_case"
            path = out_dir / f"{prefix}_{int(ecg_id):05d}_{tag}.png"

            saliency = gradcam_1d(model, signal, class_index)
            title = _case_title(
                kind, ecg_id, truth, predicted, target_label, target_kind, "Grad-CAM"
            )
            plot_saliency_overlay(signal, saliency, title, path)
            figures.append(path.name)
            case_files["targets"].append({"kind": target_kind, "label": target_label})

        # Occlusion is slow, so it runs for the top-predicted class of the
        # first few cases only (two misclassified + the control at the
        # default n_occlusion_cases=3, control being last in `cases`).
        top_index = LABELS.index(top_label)
        if occlusion_done < n_occlusion_cases:
            occlusion_done += 1
            tag = "top"
            prefix = "occlusion_control" if kind == "control" else "occlusion_case"
            occlusion_path = out_dir / f"{prefix}_{int(ecg_id):05d}_{tag}.png"
            occlusion = occlusion_saliency(
                model, signal, top_index,
                window=DEFAULT_OCCLUSION_WINDOW, stride=DEFAULT_OCCLUSION_STRIDE,
            )
            title = _case_title(
                kind, ecg_id, truth, predicted, top_label, "top",
                f"Occlusion (window={DEFAULT_OCCLUSION_WINDOW}, "
                f"stride={DEFAULT_OCCLUSION_STRIDE})",
            )
            plot_saliency_overlay(signal, occlusion, title, occlusion_path)
            figures.append(occlusion_path.name)

        per_case[str(int(ecg_id))] = case_files

    summary = {
        "run": str(run_dir.name),
        "misclassified_cases": misclassified,
        "control_case": control_id,
        "control_rule": CONTROL_RULE,
        "caveat": CAVEAT,
        "gradcam_target_layer": "stages[-1] (final residual stage, output (1, 128, T'))",
        "gradcam_reduction": (
            "alpha_c = GAP_time(d y_c/d A); CAM = ReLU(sum_c alpha_c A_c); "
            "linear upsample to T; per-lead modulation by mean |input gradient|"
        ),
        "occlusion": {
            "window": DEFAULT_OCCLUSION_WINDOW,
            "stride": DEFAULT_OCCLUSION_STRIDE,
            "n_cases": occlusion_done,
            "note": "slow method, run on a subset of cases as a sanity check",
        },
        "figures": figures,
        "per_case": per_case,
    }
    (out_dir / "saliency_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    log.info("saliency: %d figures for %d cases -> %s", len(figures), len(cases), out_dir)
    return summary
