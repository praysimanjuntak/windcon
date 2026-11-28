#!/usr/bin/env python3
"""Write a start checkpoint for fit_spiral.py whose spiral already has a measured winding-count profile.

fit_spiral.py starts every fit from one spiral: sheets model_initial_dr_per_winding voxels apart round
the umbilicus. This script puts a count profile (count_profile.py's .npz) into that start: it sets the
gap expander's latents so that sheet w at spiral angle theta and height z lies where the profile's
unrolled winding coordinate reaches w + theta / 2 pi, and leaves everything else as fit_spiral.py
builds it (flow field and linear map at the identity, the nominal spacing as the global scale).

Latents from gaps: the exact inverse of gap_parameterization.lower_bounded_gap,
    gap = min_gap + (dr - min_gap) softplus(bias + scale * x) / softplus(bias),
    x = lr_scale * latent  (transforms.GapExpandingTransform._get_pinned_scaled_logits),
so latent = (softplus^-1((gap - min_gap) / (dr - min_gap) softplus(bias)) - bias) / scale / lr_scale.
The latents lie along the spiral, winding after winding (winding w spans winding_first_logit_idx[w] to
[w + 1], theta from 0 to 2 pi), sampled by grid_sample with align_corners=True, so latent column p sits
at coordinate p * N / (N - 1) of the N latents, and row k at z = min_z + k (max_z - min_z) / (num_z - 1)
of the flow field's z-range. Latent 0 is pinned to zero by the transform (the nominal gap there).

The file is a resume checkpoint at iteration 0 with a fresh optimiser and schedule, built as
FitContext._build_model_state builds them, and no RNG state, so FIT_SPIRAL_RESUME_PATH (the <start
checkpoint> argument of experiments/annotation_free/fit_two_stage.sh, which copies it in as the first
stage's autosave_0.ckpt) starts the fit from it with the run's own seed: a fresh fit but for the gap
latents. Without --profile it writes the plain start of the run's settings, for the offline gate.

    run.sh profile_start.py --dataset <root> --overrides <run overrides.json> --out <start.ckpt> \\
        [--profile <profile.npz>] [--verify] [--anchors <records.json> ...]

--verify reloads the file through fit_spiral.py's own resume path on the CPU (FitContext.inspect_checkpoint
and FitContext.load_checkpoint against a model, optimiser and schedule built from --overrides), checks that
the loaded parameters are the ones written, and with --anchors prints the loaded start's fit windings per
true winding in the anchor scorer's ranges.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from count_profile import TWO_PI, Profile

RANGES = ((0, 20), (20, 40), (40, 70))


def villa_modules():
    from vesuvius.neural_tracing.winding_models import infer_winding_volume as villa

    sys.path.insert(0, villa._spiral_scripts_dir())
    import fit_spiral

    return fit_spiral


def build_model(config: dict, dataset: Path):
    """SpiralAndTransform as FitContext._build_model_state builds it for a fresh fit, on the CPU."""
    import torch
    from fit_session import conventional_input_paths, load_scroll_spec
    from transforms import SpiralAndTransform
    from umbilicus import json_umbilicus_z_to_yx

    spec = load_scroll_spec(dataset)
    paths = conventional_input_paths(dataset, spec)
    z_begin, z_end = int(config["z_begin"]), int(config["z_end"])
    z = np.arange(z_begin, z_end)
    centre = json_umbilicus_z_to_yx(paths.umbilicus, coordinate_scale=float(spec.umbilicus_coordinate_scale))
    radius, margin = int(config["model_flow_bounds_radius"]), int(config["model_flow_bounds_z_margin"])
    model = SpiralAndTransform(
        flow_integration_steps=config["model_num_flow_integration_steps"],
        flow_integration_solver=config["model_flow_integration_solver"],
        umbilicus_zyx=torch.from_numpy(np.concatenate([z[:, None], centre(z)], axis=-1).astype(np.float32)),
        flow_min_corner_zyx=torch.tensor([z_begin - margin, -radius, -radius], dtype=torch.int64),
        flow_max_corner_zyx=torch.tensor([z_end + margin, radius, radius], dtype=torch.int64),
        config=config,
        spiral_outward_sense=spec.spiral_outward_sense,
    )
    return model, spec, paths


def fresh_optimiser(model, config: dict):
    """The optimiser and LR schedule of FitContext._build_model_state, at iteration 0."""
    import torch
    from fit_spiral import LazyMomentAdamW, get_flow_field_high_res_lr_scale, get_flow_field_low_res_lr_scale

    low, high = [model.flow_field.flows[0]], [model.flow_field.flows[1]]
    gap = list(model.gap_expander_params.parameters())
    linear = [model.linear_logits]
    grouped = {id(p) for p in low + high + gap + linear}
    other = [p for p in model.parameters() if id(p) not in grouped]
    high_scale, low_scale = get_flow_field_high_res_lr_scale(config, 0), get_flow_field_low_res_lr_scale(config)
    lr = config["optimizer_learning_rate"]
    groups = [
        {"params": other, "weight_decay": 0.0},
        {"params": linear, "weight_decay": 0.0},
        {"params": gap, "weight_decay": config["optimizer_weight_decay_gap_expander"]},
        {"params": low, "weight_decay": config["optimizer_weight_decay_flow_field"], "lr": lr * low_scale, "lr_scale": low_scale},
        {"params": high, "weight_decay": config["optimizer_weight_decay_flow_field"], "lr": lr * high_scale,
         "lr_scale": high_scale},
    ]
    optimiser = LazyMomentAdamW(groups, lr=lr, betas=(0.9, 0.999), eps=1.0e-8, fused=True)
    if config["optimizer_exp_lr_schedule"]:
        gamma = config["optimizer_lr_final_factor"] ** (1.0 / max(1, config["optimizer_num_training_steps"]))
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=gamma)
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: 1.0)
    return optimiser, scheduler


def latent_layout(model):
    """Winding index, turn fraction (theta / 2 pi) of every latent column, and the height of every latent row."""
    params = model.gap_expander_params
    index = params.winding_first_logit_idx.double().numpy()
    windings = len(params.num_by_winding)
    _, _, rows, columns = params.logits.shape
    coordinate = np.arange(columns) * index[-1] / (columns - 1)
    winding = np.clip(np.searchsorted(index, coordinate, side="right") - 1, 0, windings - 1)
    turn = (coordinate - index[winding]) / (index[winding + 1] - index[winding])
    low, high = float(model.flow_min_corner_zyx[0]), float(model.flow_max_corner_zyx[0])
    z = low + np.arange(rows) * (high - low) / (rows - 1)
    return winding, turn, z


def gap_constants(model, config: dict) -> tuple[float, float, float, float, float]:
    dr = float(model.get_dr_per_winding().detach())
    return dr, model.gap_min_gap, model.gap_softplus_bias, model.gap_softplus_scale, float(config["model_gap_expander_lr_scale"])


def latents_from_gaps(gaps: np.ndarray, dr, min_gap, bias, scale, lr_scale) -> np.ndarray:
    """The exact inverse of gap_parameterization.lower_bounded_gap, divided by the latent's lr scale."""
    if np.any(gaps <= min_gap):
        raise ValueError(f"gaps must exceed model_gap_expander_min_gap ({min_gap}); smallest {gaps.min():.3f}")
    target = (gaps - min_gap) / (dr - min_gap) * np.logaddexp(0.0, bias)  # softplus(bias + scale x)
    inverse = target + np.log(-np.expm1(-target))  # softplus^-1, stable for every positive value
    return (inverse - bias) / scale / lr_scale


def gaps_from_latents(latents: np.ndarray, dr, min_gap, bias, scale, lr_scale) -> np.ndarray:
    """gap_parameterization.lower_bounded_gap in float64, for the round trip."""
    return min_gap + (dr - min_gap) * np.logaddexp(0.0, bias + scale * lr_scale * latents) / np.logaddexp(0.0, bias)


def profile_targets(model, profile: Profile) -> dict:
    """Target gap of every latent: the radius between the profile's unrolled coordinates u and u + 1 at its angle."""
    winding, turn, z = latent_layout(model)
    theta = TWO_PI * turn
    rows, columns = len(z), len(winding)
    tt = np.broadcast_to(theta, (rows, columns)).ravel()
    zz = np.broadcast_to(z[:, None], (rows, columns)).ravel()
    u = np.broadcast_to(winding + turn, (rows, columns)).ravel()
    inner = profile.radius(u, tt, zz)
    outer = profile.radius(u + 1.0, tt, zz)
    return {"gaps": (outer - inner).reshape(rows, columns), "inner": inner.reshape(rows, columns), "winding": winding,
            "turn": turn, "z": z}


def payload(model, optimiser, scheduler, config: dict, spec, checkpoint_io) -> dict:
    """FitContext._checkpoint_payload of a fresh fit at iteration 0, without RNG state."""
    state = model.state_dict()
    z_begin, z_end = int(config["z_begin"]), int(config["z_end"])
    return {
        "schema_version": 2,
        "model_state_sha256": checkpoint_io.model_state_sha256(state, (), z_begin, z_end),
        "completed_iterations": 0,
        "spiral_and_transform": state,
        "optimiser": optimiser.state_dict(),
        "scheduler": scheduler.state_dict(),
        "cfg": dict(config),
        "requested_config": dict(config),
        "resolved_config": dict(config),
        "lasagna_scale": int(spec.lasagna_scale),
        "lasagna_group": spec.normal_zarr_group,
        "base_shape_zyx": list(spec.base_shape_zyx) if spec.base_shape_zyx is not None else None,
        "winding_inference_fingerprint": None,
        "z_begin": z_begin,
        "z_end": z_end,
        "spiral_outward_sense": spec.spiral_outward_sense,
        "z_direction_is_top_to_bottom": spec.z_direction_is_top_to_bottom,
        # no RNG state: FitContext._restore_rng_state skips None, so the run's own seed holds
        "numpy_rng_state": None,
        "torch_cpu_rng_state": None,
        "torch_cuda_rng_states": None,
        "input_manifest": {},
        "preview_first_winding": 10,
        "profile_start": None,
    }


def start_coordinate(model, zyx: np.ndarray) -> np.ndarray:
    """The model's winding coordinate at scan points (z, y, x), as mesh_windings.winding_coordinate reads it."""
    import torch
    from sample_spiral import get_theta_and_radii

    with torch.inference_mode():
        transform = model.get_slice_to_spiral_transform()
        dr = model.get_dr_per_winding()
        points = torch.from_numpy(np.ascontiguousarray(zyx)).to(torch.float32)
        chunk = 1 << 18
        spiral = torch.cat([transform(points[i : i + chunk]) for i in range(0, len(points), chunk)])
        _, _, shifted = get_theta_and_radii(spiral[:, 1:], dr)
        return (shifted / dr).double().numpy()


def anchor_slopes(model, anchors: list[Path], z_range) -> dict:
    """anchor_windings.py's fit windings per true winding, read from a model in memory."""
    records = [record for path in anchors for record in json.loads(Path(path).read_text())]
    xyz = np.array([record["p"] for record in records], dtype=np.float64)
    number = np.array([record["wind_a"] for record in records], dtype=np.float64)
    inside = (xyz[:, 2] >= z_range[0] + 2) & (xyz[:, 2] < z_range[1] - 2)
    coordinate = start_coordinate(model, xyz[inside][:, ::-1])
    number = number[inside]
    return {f"{low}-{high}": float(np.polyfit(number[(number >= low) & (number < high)],
                                              coordinate[(number >= low) & (number < high)], 1)[0]) for low, high in RANGES}


def verify(path: Path, config: dict, dataset: Path, expected: dict, anchors: list[Path]) -> dict:
    """Load the file through fit_spiral.py's resume path on the CPU and compare it with what was written."""
    import torch
    from checkpoint_io import load_checkpoint_cpu
    from fit_spiral import FitContext

    model, spec, paths = build_model(config, dataset)
    optimiser, scheduler = fresh_optimiser(model, config)
    initial_lrs = [group["lr"] for group in optimiser.param_groups]
    live = SimpleNamespace(
        config=config, lasagna_scale=int(spec.lasagna_scale), normal_zarr_group=spec.normal_zarr_group,
        spiral_outward_sense=spec.spiral_outward_sense, z_direction_is_top_to_bottom=spec.z_direction_is_top_to_bottom,
        base_shape_zyx=spec.base_shape_zyx, paths=paths, winding_model_mode=False, winding_inference=None,
        model_z_begin=int(config["z_begin"]), model_z_end=int(config["z_end"]), spiral_and_transform=model,
        optimiser=optimiser, lr_scheduler=scheduler, gap_expander_params=list(model.gap_expander_params.parameters()),
    )
    checkpoint = load_checkpoint_cpu(str(path))
    verdict = FitContext.inspect_checkpoint(live, checkpoint, source=str(path))
    if not verdict.accepted:
        raise SystemExit(f"fit_spiral.py would refuse {path}: {verdict.reasons}")
    FitContext.load_checkpoint(live, checkpoint)
    loaded = model.state_dict()
    identical = all(torch.equal(loaded[key], expected[key]) for key in expected)
    report = {
        "accepted": True,
        "resumes_at_iteration": verdict.completed_iterations,
        "parameters_identical": bool(identical),
        "optimiser_state_empty": len(optimiser.state) == 0,
        "lrs_after_load_equal_fresh": [group["lr"] for group in optimiser.param_groups] == initial_lrs,
        "scheduler_last_epoch": scheduler.last_epoch,
        "gap_weight_decay": [group["weight_decay"] for group in optimiser.param_groups][2],
    }
    if anchors:
        report["anchor_slopes_of_loaded_start"] = anchor_slopes(model, anchors, (int(config["z_begin"]), int(config["z_end"])))
    return report


def steepness(profile: Profile, z_range: tuple[int, int], edge: float) -> dict:
    """How steeply the start's sheets run, inside the scroll: radius change per voxel along a sheet (0 for a circle;
    16 / (2 pi r) for the plain start) and per slice of height. A tear would show as a large maximum."""
    step = TWO_PI / 720
    u = np.linspace(1, 140, 278)
    t = np.arange(720) * step
    uu, tt = (a.ravel() for a in np.meshgrid(u, t, indexing="ij"))
    along, across = [], []
    for z in np.linspace(z_range[0] + 1, z_range[1] - 2, 9):
        zz = np.full(uu.size, z)
        r = profile.radius(uu + tt / TWO_PI, tt, zz)
        ahead = profile.radius(uu + (tt + step) / TWO_PI, (tt + step) % TWO_PI, zz)
        above = profile.radius(uu + tt / TWO_PI, tt, zz + 1)
        inside = r < edge
        along.append((np.abs(ahead - r) / (r * step))[inside])
        across.append(np.abs(above - r)[inside])
    along, across = np.concatenate(along), np.concatenate(across)
    return {
        "along_sheet_dr_per_voxel_of_arc": {"median": float(np.median(along)), "p99": float(np.percentile(along, 99)),
                                            "max": float(along.max())},
        "across_height_dr_per_slice": {"median": float(np.median(across)), "p99": float(np.percentile(across, 99)),
                                       "max": float(across.max())},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", type=Path, required=True, help="dataset root (spiral-scroll.json, umbilicus.json)")
    ap.add_argument("--overrides", type=Path, required=True, help="the overrides JSON the fit will run with")
    ap.add_argument("--out", type=Path, required=True, help="start checkpoint to write")
    ap.add_argument("--profile", type=Path, help="count_profile.py's .npz; without it the plain start is written")
    ap.add_argument("--verify", action="store_true", help="reload through fit_spiral.py's resume path and compare")
    ap.add_argument("--anchors", type=Path, action="append", default=[], help="with --verify: anchor slopes of the loaded start")
    args = ap.parse_args()

    villa_modules()
    import checkpoint_io
    import torch
    from config import Config

    torch.set_num_threads(min(8, torch.get_num_threads()))
    config = Config(json.loads(args.overrides.read_text())).as_dict()
    model, spec, _ = build_model(config, args.dataset)
    report = {"overrides": str(args.overrides), "dataset": str(args.dataset), "profile": str(args.profile) if args.profile else None}
    constants = gap_constants(model, config)
    dr, min_gap, bias, scale, lr_scale = constants
    report["gap_constants"] = dict(zip(("dr", "min_gap", "softplus_bias", "softplus_scale", "lr_scale"), constants))
    if args.profile:
        profile = Profile(args.profile)
        data = np.load(args.profile)
        if tuple(int(v) for v in data["z_range"]) != (int(config["z_begin"]), int(config["z_end"])):
            raise SystemExit(f"the profile was measured over z {tuple(data['z_range'])}, the fit runs over "
                             f"{config['z_begin']}-{config['z_end']}")
        if str(data["sense"]) != spec.spiral_outward_sense:
            raise SystemExit(f"the profile's sense {data['sense']} is not the scroll's {spec.spiral_outward_sense}")
        targets = profile_targets(model, profile)
        gaps = targets["gaps"]
        latents = latents_from_gaps(gaps, *constants)
        report["pinned_latent_target_gap"] = float(gaps[:, 0].mean())
        latents[:, 0] = 0.0  # pinned by the transform: winding 0 at theta 0 keeps the nominal gap
        logits = model.gap_expander_params.logits
        with torch.no_grad():
            logits.copy_(torch.from_numpy(latents[None, None]).to(logits.dtype))
        # round trip in float64 from the float32 latents actually stored, and through villa's own float32 map
        stored = logits.detach().double().numpy()[0, 0]
        back = gaps_from_latents(stored, *constants)
        from gap_parameterization import lower_bounded_gap

        villa_back = lower_bounded_gap(logits.detach()[0, 0] * lr_scale, model.get_dr_per_winding().detach(), min_gap, bias,
                                       scale).double().numpy()
        free = np.ones_like(gaps, dtype=bool)
        free[:, 0] = False
        edge = float(np.max(data["edge"]))
        inside = free & (targets["inner"] < edge)
        report["round_trip"] = {
            "max_abs_gap_error_float64": float(np.abs(back - gaps)[free].max()),
            "max_abs_gap_error_villa_float32": float(np.abs(villa_back - gaps)[free].max()),
            "max_rel_gap_error_villa_float32": float((np.abs(villa_back - gaps) / gaps)[free].max()),
        }
        # the start's sheets through the transform itself, against the profile's radii, inside the scroll
        rng = np.random.default_rng(0)
        theta = rng.uniform(0, TWO_PI, 2000)
        z = rng.uniform(config["z_begin"], config["z_end"], 2000)
        from transforms import GapExpandingTransform

        expander = model._get_transform_parts()[0]
        assert isinstance(expander, GapExpandingTransform)
        with torch.no_grad():
            radii = expander.get_transformed_winding_radii(torch.from_numpy(theta).float(), torch.from_numpy(z).float())
        radii = radii.double().numpy()
        windings = np.arange(radii.shape[1])
        expected = profile.radius((windings[None] + theta[:, None] / TWO_PI).ravel(), np.repeat(theta, len(windings)),
                                  np.repeat(z, len(windings))).reshape(radii.shape)
        within = expected < edge
        report["sheets_vs_profile_inside_scroll_voxels"] = {
            "max_abs": float(np.abs(radii - expected)[within].max()),
            "p99_abs": float(np.percentile(np.abs(radii - expected)[within], 99)),
        }
        # capacity: the last sheet the latents place, and the dense losses' outer winding, must lie beyond the scroll
        last = radii[:, -1]
        shell_index = int(config["shell_outer_winding_idx"] or 0)
        report["capacity"] = {
            "capacity_windings": int(config["model_gap_expander_capacity_windings"]),
            "last_controlled_sheet_radius_min": float(last.min()),
            "scroll_edge_max": edge,
            "shell_outer_winding_idx": shell_index,
            "sheet_at_shell_outer_winding_idx_radius_min": float(radii[:, min(shell_index, radii.shape[1] - 1)].min()),
        }
        if last.min() <= edge:
            raise SystemExit(f"capacity: the last sheet lies at radius {last.min():.0f} somewhere, inside the scroll's "
                             f"edge {edge:.0f}; raise model_gap_expander_capacity_windings")
        report["target_gaps_inside_scroll"] = {
            "min": float(gaps[inside].min()), "p1": float(np.percentile(gaps[inside], 1)),
            "median": float(np.median(gaps[inside])), "p99": float(np.percentile(gaps[inside], 99)), "max": float(gaps[inside].max()),
            "below_min_spacing_barrier": int((gaps[inside] < float(config["dense_min_spacing_d_min_wv"])).sum()),
            "min_spacing_barrier": float(config["dense_min_spacing_d_min_wv"]),
        }
        report["sheet_steepness"] = steepness(profile, (int(config["z_begin"]), int(config["z_end"])), edge)
    optimiser, scheduler = fresh_optimiser(model, config)
    document = payload(model, optimiser, scheduler, config, spec, checkpoint_io)
    document["profile_start"] = {"profile": str(args.profile) if args.profile else None, "overrides": str(args.overrides)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(args.out.name + ".tmp")
    torch.save(document, temporary)
    temporary.replace(args.out)
    report["written"] = str(args.out)
    if args.verify:
        report["verify"] = verify(args.out, config, args.dataset, {k: v.clone() for k, v in model.state_dict().items()},
                                  args.anchors)
    print(json.dumps(report, indent=1))
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
