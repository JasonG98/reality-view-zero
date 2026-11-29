"""采样对比图导出（上下文 4 图 | 预测 | 真值 | 差异，SPEC §7.6、§9）。"""

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from rvz.config import Config
from rvz.data.dataset import collate_samples, make_dataset
from rvz.data.schema import CAM_ORDER
from rvz.device import get_device
from rvz.evaluate.charts import build_qualitative_panel, plot_drift_curves, plot_pareto_steps
from rvz.evaluate.metrics import (
    LpipsEvaluator,
    git_hash,
    load_checkpoint_bundle,
    lpips_score,
    make_lpips_metric,
    predict_batch,
    psnr,
    ssim,
    to_unit_range,
)
from rvz.evaluate.rollout import rollout_trajectories_batch
from rvz.models.encoder import FrozenEncoder
from rvz.models.generator import Generator

JsonValue = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]


def _tensor_to_pil(unit_chw: torch.Tensor) -> Image.Image:
    arr = (unit_chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def _render_context_grid(robot_rgb_step: np.ndarray, tile_size: int) -> Image.Image:
    grid = Image.new("RGB", (tile_size * 2, tile_size * 2), "black")
    for cam_idx, cam_name in enumerate(CAM_ORDER):
        img = Image.fromarray(robot_rgb_step[cam_idx])
        if img.size != (tile_size, tile_size):
            img = img.resize((tile_size, tile_size), Image.Resampling.NEAREST)
        x = (cam_idx % 2) * tile_size
        y = (cam_idx // 2) * tile_size
        grid.paste(img, (x, y))
        ImageDraw.Draw(grid).text((x + 4, y + 4), cam_name, fill="white", stroke_width=1, stroke_fill="black")
    return grid


def sample_checkpoint(
    checkpoint_path: str | Path,
    cfg: Config,
    *,
    seed: int,
    step: int = 1,
    drone_index: int = 0,
    steps: int = 50,
    out_dir: str | Path = "runs/samples/latest",
    use_ema: bool = True,
    sample_seed: int = 0,
    lpips_metric: LpipsEvaluator | None = None,
    encoder: FrozenEncoder | None = None,
    device: torch.device | None = None,
) -> dict[str, Path]:
    """用指定 checkpoint 对 `(seed, step, drone_index)` 采样并导出对比图与指标 JSON。"""
    if step < 1:
        raise ValueError(f"step 必须 >= 1（需要 {{t-1, t}} 上下文）：{step}")
    if drone_index < 0:
        raise ValueError(f"drone_index 必须非负：{drone_index}")

    target_device = device if device is not None else get_device()
    bundle = load_checkpoint_bundle(checkpoint_path, use_ema=use_ema, device=target_device, encoder=encoder)
    stage, model, using_ema = bundle.stage, bundle.model, bundle.using_ema

    dataset = make_dataset(cfg, split=None, use_cache=bundle.encoder is None, seeds=[seed])
    sample_idx = dataset.find_index(seed, step, drone_index)
    sample_item = dataset[sample_idx]
    batch = collate_samples([sample_item]).to(target_device)
    sample_gen = torch.Generator().manual_seed(sample_seed)
    with torch.no_grad():
        pred = predict_batch(
            stage,
            model,
            batch,
            steps=steps,
            generator=sample_gen,
            encoder=bundle.encoder,
            sampler_kind=bundle.sampler_kind,
        )

    pred_unit = to_unit_range(pred)
    tgt_unit = to_unit_range(batch.tgt_rgb)
    diff_unit = (pred_unit - tgt_unit).abs().mul(2.0).clamp(0.0, 1.0)

    metric = lpips_metric if lpips_metric is not None else make_lpips_metric(target_device)
    lpips_val = float(lpips_score(pred_unit, tgt_unit, metric=metric).item())
    psnr_val = float(psnr(pred_unit, tgt_unit).item())
    ssim_val = float(ssim(pred_unit, tgt_unit).item())

    npz_path = Path(cfg.data.raw_dir) / f"ep_{seed:06d}.npz"
    with np.load(npz_path, allow_pickle=False) as loaded:
        robot_rgb_step = np.array(loaded["robot_rgb"][step], dtype=np.uint8, copy=True)

    pred_img = _tensor_to_pil(pred_unit[0])
    gt_img = _tensor_to_pil(tgt_unit[0])
    diff_img = _tensor_to_pil(diff_unit[0])

    display_size = max(256, pred_img.width, pred_img.height)
    context_img = _render_context_grid(robot_rgb_step, display_size // 2)
    pred_disp = pred_img.resize((display_size, display_size), Image.Resampling.NEAREST)
    gt_disp = gt_img.resize((display_size, display_size), Image.Resampling.NEAREST)
    diff_disp = diff_img.resize((display_size, display_size), Image.Resampling.NEAREST)

    header_h = 36
    comparison = Image.new("RGB", (display_size * 4, display_size + header_h), (24, 24, 24))
    draw = ImageDraw.Draw(comparison)
    pred_label = (
        f"2. Pred ({stage}, {steps} steps)" if stage in ("fm", "fm_rec", "meanflow", "lora") else f"2. Pred ({stage})"
    )
    panels = (
        (f"1. Context 4 cams (seed={seed}, t={step})", context_img),
        (pred_label, pred_disp),
        (f"3. Ground Truth (m={drone_index})", gt_disp),
        ("4. Abs Diff (x2)", diff_disp),
    )
    for panel_idx, (title, img) in enumerate(panels):
        x = panel_idx * display_size
        draw.text((x + 6, 4), title, fill="white")
        comparison.paste(img, (x, header_h))
    draw.text(
        (6, 19),
        f"LPIPS={lpips_val:.4f} | PSNR={psnr_val:.2f} dB | SSIM={ssim_val:.4f} | ema={using_ema}",
        fill=(200, 230, 255),
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    outputs = {
        "pred": out_path / "pred.png",
        "gt": out_path / "gt.png",
        "diff": out_path / "diff.png",
        "comparison": out_path / "comparison.png",
        "metrics": out_path / "metrics.json",
    }
    pred_img.save(outputs["pred"])
    gt_img.save(outputs["gt"])
    diff_img.save(outputs["diff"])
    comparison.save(outputs["comparison"])
    metrics_payload = {
        "checkpoint": str(Path(checkpoint_path)),
        "stage": stage,
        "use_ema": using_ema,
        "seed": seed,
        "step": step,
        "drone_index": drone_index,
        "sample_steps": steps if stage in ("fm", "fm_rec", "meanflow", "lora") else None,
        "sample_seed": sample_seed,
        "lpips": round(lpips_val, 6),
        "psnr": round(psnr_val, 6),
        "ssim": round(ssim_val, 6),
    }
    outputs["metrics"].write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return outputs


def sample_rollout_checkpoint(
    checkpoint_path: str | Path,
    cfg: Config,
    *,
    seed: int,
    start_step: int = 1,
    drone_index: int = 0,
    rollout_steps: int = 10,
    steps: int = 50,
    prev_noise_infer: float | None = None,
    out_dir: str | Path = "runs/samples/rollout",
    use_ema: bool = True,
    sample_seed: int = 0,
    lpips_metric: LpipsEvaluator | None = None,
    encoder: FrozenEncoder | None = None,
    device: torch.device | None = None,
) -> dict[str, Path]:
    """对单条无人机轨迹执行 K 步滚动推理，导出 3×K 对比条带图（Pred / GT / Diff）与逐帧指标 JSON。"""
    if start_step < 1 or rollout_steps < 1:
        raise ValueError(f"start_step ({start_step}) 与 rollout_steps ({rollout_steps}) 必须为正整数")
    if drone_index < 0:
        raise ValueError(f"drone_index 必须非负：{drone_index}")
    noise_infer = cfg.eval.prev_noise_infer if prev_noise_infer is None else prev_noise_infer

    target_device = device if device is not None else get_device()
    bundle = load_checkpoint_bundle(checkpoint_path, use_ema=use_ema, device=target_device, encoder=encoder)
    stage, model, using_ema = bundle.stage, bundle.model, bundle.using_ema
    if stage not in ("fm", "fm_rec", "meanflow", "lora") or not isinstance(model, Generator):
        raise ValueError(f"滚动采样仅支持 fm/fm_rec/meanflow/lora checkpoint，收到 stage={stage!r}")

    dataset = make_dataset(cfg, split=None, use_cache=bundle.encoder is None, seeds=[seed])
    sample_gen = torch.Generator().manual_seed(sample_seed)
    step_pairs = rollout_trajectories_batch(
        stage,
        model,
        dataset,
        [(seed, drone_index)],
        start_step=start_step,
        rollout_steps=rollout_steps,
        steps=steps,
        prev_noise_infer=noise_infer,
        device=target_device,
        generator=sample_gen,
        encoder=bundle.encoder,
        sampler_kind=bundle.sampler_kind,
    )

    metric = lpips_metric if lpips_metric is not None else make_lpips_metric(target_device)
    per_step_records: list[dict[str, int | float]] = []
    pred_imgs: list[Image.Image] = []
    gt_imgs: list[Image.Image] = []
    diff_imgs: list[Image.Image] = []

    for offset, (pred, tgt) in enumerate(step_pairs):
        pred_unit = to_unit_range(pred)
        tgt_unit = to_unit_range(tgt)
        diff_unit = (pred_unit - tgt_unit).abs().mul(2.0).clamp(0.0, 1.0)
        per_step_records.append(
            {
                "step_idx": offset + 1,
                "t": start_step + offset,
                "lpips": round(float(lpips_score(pred_unit, tgt_unit, metric=metric).item()), 6),
                "psnr": round(float(psnr(pred_unit, tgt_unit).item()), 6),
                "ssim": round(float(ssim(pred_unit, tgt_unit).item()), 6),
            }
        )
        pred_imgs.append(_tensor_to_pil(pred_unit[0]))
        gt_imgs.append(_tensor_to_pil(tgt_unit[0]))
        diff_imgs.append(_tensor_to_pil(diff_unit[0]))

    display_indices = (
        list(range(rollout_steps))
        if rollout_steps <= 12
        else sorted({round(i * (rollout_steps - 1) / 9) for i in range(10)})
    )
    tile = max(128, pred_imgs[0].width, pred_imgs[0].height)
    label_w = 56
    header_h = 40
    col_header_h = 20
    canvas = Image.new("RGB", (label_w + tile * len(display_indices), header_h + col_header_h + tile * 3), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)

    step1_lpips = float(per_step_records[0]["lpips"])
    step_k_lpips = float(per_step_records[-1]["lpips"])
    drift_ratio = round(step_k_lpips / max(step1_lpips, 1e-8), 6)
    noise_desc = f"prev_noise={noise_infer:.2f}" if model.use_prev else "no_rec"
    end_step = start_step + rollout_steps - 1
    draw.text(
        (8, 6),
        f"Rollout {stage} ({steps} steps, {noise_desc}) | seed={seed} m={drone_index} t={start_step}..{end_step}",
        fill="white",
    )
    draw.text(
        (8, 22),
        f"LPIPS step1={step1_lpips:.4f} -> step{rollout_steps}={step_k_lpips:.4f} | "
        f"drift_ratio={drift_ratio:.3f} | ema={using_ema}",
        fill=(200, 230, 255),
    )

    for row_idx, row_name in enumerate(("Pred", "GT", "Diffx2")):
        y = header_h + col_header_h + row_idx * tile + tile // 2 - 6
        draw.text((6, y), row_name, fill="white")

    for col_pos, col_idx in enumerate(display_indices):
        x = label_w + col_pos * tile
        rec = per_step_records[col_idx]
        draw.text((x + 4, header_h + 3), f"k{rec['step_idx']} t={rec['t']} L={rec['lpips']:.3f}", fill=(230, 230, 230))
        for row_idx, img_list in enumerate((pred_imgs, gt_imgs, diff_imgs)):
            img = img_list[col_idx]
            if img.size != (tile, tile):
                img = img.resize((tile, tile), Image.Resampling.NEAREST)
            canvas.paste(img, (x, header_h + col_header_h + row_idx * tile))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    outputs = {
        "strip": out_path / "rollout_strip.png",
        "metrics": out_path / "metrics.json",
    }
    canvas.save(outputs["strip"])
    payload = {
        "checkpoint": str(Path(checkpoint_path)),
        "stage": stage,
        "use_ema": using_ema,
        "seed": seed,
        "start_step": start_step,
        "drone_index": drone_index,
        "rollout_steps": rollout_steps,
        "sample_steps": steps,
        "prev_noise_infer": noise_infer if model.use_prev else None,
        "sample_seed": sample_seed,
        "step1_lpips": step1_lpips,
        "stepK_lpips": step_k_lpips,
        "drift_ratio": drift_ratio,
        "per_step": per_step_records,
    }
    outputs["metrics"].write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return outputs


def _load_json_dict(path: str | Path) -> dict[str, JsonValue]:
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"JSON 顶层应为对象：{path}")
    return loaded


def _extract_metric_row(label: str, path: str | Path, step_key: str | None) -> dict[str, JsonValue]:
    raw = _load_json_dict(path)
    target = raw
    if "results_by_steps" in raw and isinstance(raw["results_by_steps"], dict):
        by_steps = raw["results_by_steps"]
        chosen = step_key if step_key is not None else next(iter(by_steps))
        entry = by_steps[str(chosen)]
        assert isinstance(entry, dict)
        target = entry
    return {
        "label": label,
        "source": str(path),
        "split": target.get("split"),
        "num_samples": target.get("num_samples"),
        "sample_steps": target.get("sample_steps"),
        "ablation": target.get("ablation", "none"),
        "lpips": target["lpips"],
        "psnr": target["psnr"],
        "ssim": target["ssim"],
        "buckets": target.get("buckets"),
        "foreground_metrics": target.get("foreground_metrics"),
    }


def _format_metric_table(title: str, rows: list[dict[str, JsonValue]]) -> list[str]:
    if not rows:
        return []
    lines = [
        f"## {title}",
        "",
        "| Model / Variant | Split | Steps | LPIPS ↓ | PSNR (dB) ↑ | SSIM ↑ |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lp = row["lpips"]
        ps = row["psnr"]
        ss = row["ssim"]
        assert isinstance(lp, dict) and isinstance(ps, dict) and isinstance(ss, dict)
        steps_text = "-" if row["sample_steps"] is None else str(row["sample_steps"])
        lines.append(
            f"| {row['label']} | {row['split']} | {steps_text} | "
            f"{float(lp['mean']):.4f}±{float(lp['std']):.4f} | "
            f"{float(ps['mean']):.2f}±{float(ps['std']):.2f} | "
            f"{float(ss['mean']):.4f}±{float(ss['std']):.4f} |"
        )
    lines.append("")
    return lines


def build_report(
    manifest: Mapping[str, JsonValue],
    out_dir: str | Path,
) -> dict[str, Path]:
    """M7 综合报告汇总（SPEC §7.6、ARCH §5.6）：生成 report.json、summary.md 及漂移/帕累托/定性图。"""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    main_rows: list[dict[str, JsonValue]] = []
    for item in manifest.get("main_table", []) if isinstance(manifest.get("main_table"), list) else []:
        assert isinstance(item, dict)
        step_val = item.get("steps")
        main_rows.append(
            _extract_metric_row(str(item["label"]), str(item["path"]), str(step_val) if step_val is not None else None)
        )

    ablation_rows: list[dict[str, JsonValue]] = []
    for item in manifest.get("ablations", []) if isinstance(manifest.get("ablations"), list) else []:
        assert isinstance(item, dict)
        step_val = item.get("steps")
        ablation_rows.append(
            _extract_metric_row(str(item["label"]), str(item["path"]), str(step_val) if step_val is not None else None)
        )

    bucket_sections: dict[str, JsonValue] = {}
    for item in manifest.get("buckets", []) if isinstance(manifest.get("buckets"), list) else []:
        assert isinstance(item, dict)
        step_val = item.get("steps")
        extracted = _extract_metric_row(
            str(item["label"]), str(item["path"]), str(step_val) if step_val is not None else None
        )
        bucket_sections[str(item["label"])] = extracted["buckets"]

    rollout_rows: list[dict[str, JsonValue]] = []
    drift_series: list[tuple[str, list[float]]] = []
    for item in manifest.get("rollouts", []) if isinstance(manifest.get("rollouts"), list) else []:
        assert isinstance(item, dict)
        raw = _load_json_dict(str(item["path"]))
        per_step = raw["per_step"]
        assert isinstance(per_step, list)
        curve = [float(step_item["lpips"]["mean"]) for step_item in per_step if isinstance(step_item, dict)]  # type: ignore[index]
        label = str(item["label"])
        drift_series.append((label, curve))
        rollout_rows.append(
            {
                "label": label,
                "source": str(item["path"]),
                "sample_steps": raw.get("sample_steps"),
                "drop_cams": raw.get("drop_cams", 0),
                "step1_lpips": raw["step1_lpips"],
                "stepK_lpips": raw["stepK_lpips"],
                "drift_ratio": raw["drift_ratio"],
                "overall_lpips": raw["overall_lpips"],
                "temporal_flicker_l1": raw.get("temporal_flicker_l1"),
                "temporal_flicker_ratio": raw.get("temporal_flicker_ratio"),
                "lpips_curve": curve,
            }
        )

    bench_rows: list[dict[str, JsonValue]] = []
    for item in manifest.get("benchmarks", []) if isinstance(manifest.get("benchmarks"), list) else []:
        assert isinstance(item, dict)
        raw = _load_json_dict(str(item["path"]))
        bench_rows.append({"label": str(item["label"]), "source": str(item["path"]), "data": raw})

    if drift_series:
        outputs["drift_curves"] = plot_drift_curves(drift_series, out_path / "drift_curves.png")

    pareto_raw = manifest.get("pareto_points", [])
    if isinstance(pareto_raw, list) and pareto_raw:
        pts = [
            (str(pt["label"]), float(pt["latency_ms"]), float(pt["lpips"])) for pt in pareto_raw if isinstance(pt, dict)
        ]
        if pts:
            outputs["pareto_steps"] = plot_pareto_steps(pts, out_path / "pareto_steps.png")

    qual_raw = manifest.get("qualitative_rows", [])
    if isinstance(qual_raw, list) and qual_raw:
        panel_rows: list[tuple[str, list[tuple[str, Path]]]] = []
        for row_item in qual_raw:
            assert isinstance(row_item, dict)
            cols_raw = row_item["columns"]
            assert isinstance(cols_raw, list)
            cols = [(str(c["label"]), Path(str(c["path"]))) for c in cols_raw if isinstance(c, dict)]
            panel_rows.append((str(row_item["label"]), cols))
        if panel_rows:
            outputs["qualitative_grid"] = build_qualitative_panel(panel_rows, out_path / "qualitative_grid.png")

    summary_payload: dict[str, JsonValue] = {
        "title": str(manifest.get("title", "reality-view-zero v1 Evaluation Report")),
        "timestamp": datetime.now(UTC).isoformat(),
        "git_hash": git_hash(),
        "main_table": main_rows,
        "ablations": ablation_rows,
        "buckets": bucket_sections,
        "rollouts": rollout_rows,
        "benchmarks": bench_rows,
        "artifacts": {k: str(v) for k, v in outputs.items()},
    }
    report_json = out_path / "report.json"
    report_json.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    outputs["report_json"] = report_json

    md_lines: list[str] = [f"# {summary_payload['title']}", ""]
    md_lines.extend(_format_metric_table("Main Comparison", main_rows))
    md_lines.extend(_format_metric_table("Ablations", ablation_rows))

    if bucket_sections:
        md_lines.append("## Bucket Breakdown (SPEC §7.3)")
        md_lines.append("")
        for model_label, dims in bucket_sections.items():
            if not isinstance(dims, dict):
                continue
            md_lines.append(f"### {model_label}")
            md_lines.append("")
            md_lines.append("| Dimension | Bucket | Count | LPIPS ↓ | PSNR (dB) ↑ | SSIM ↑ |")
            md_lines.append("|---|---|---:|---:|---:|---:|")
            for dim_name, bmap in dims.items():
                if not isinstance(bmap, dict):
                    continue
                for b_name, stats in bmap.items():
                    assert isinstance(stats, dict)
                    if int(stats["count"]) == 0 or stats["lpips"] is None:
                        md_lines.append(f"| {dim_name} | {b_name} | 0 | — | — | — |")
                    else:
                        lp, ps, ss = stats["lpips"], stats["psnr"], stats["ssim"]
                        assert isinstance(lp, dict) and isinstance(ps, dict) and isinstance(ss, dict)
                        md_lines.append(
                            f"| {dim_name} | {b_name} | {stats['count']} | "
                            f"{float(lp['mean']):.4f} | {float(ps['mean']):.2f} | {float(ss['mean']):.4f} |"
                        )
            md_lines.append("")

    if any(r.get("foreground_metrics") for r in [*main_rows, *ablation_rows]):
        md_lines.append("## Foreground Metrics (M9/M10)")
        md_lines.append("")
        md_lines.append("| Model / Variant | Region | Samples | Pixel Ratio | LPIPS ↓ | PSNR (dB) ↑ |")
        md_lines.append("|---|---|---:|---:|---:|---:|")
        for row in [*main_rows, *ablation_rows]:
            fg_map = row.get("foreground_metrics")
            if not isinstance(fg_map, dict):
                continue
            for region_name, stats in fg_map.items():
                if not isinstance(stats, dict):
                    continue
                md_lines.append(
                    f"| {row['label']} | {region_name} | {stats['num_samples']} | "
                    f"{float(stats['pixel_ratio']) * 100:.2f}% | "
                    f"{float(stats['lpips_mean']):.4f}±{float(stats['lpips_std']):.4f} | "
                    f"{float(stats['psnr_mean']):.2f}±{float(stats['psnr_std']):.2f} |"
                )
        md_lines.append("")

    if rollout_rows:
        md_lines.append("## Rollout Drift & Temporal Flicker")
        md_lines.append("")
        md_lines.append(
            "| Model | Steps | Drop Cams | Step1 | StepK | Drift Ratio | Mean LPIPS | Flicker L1 | Flicker Ratio |"
        )
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rollout_rows:
            olp = r["overall_lpips"]
            assert isinstance(olp, dict)
            fl1 = "-" if r["temporal_flicker_l1"] is None else f"{float(r['temporal_flicker_l1']):.4f}"
            fr = "-" if r["temporal_flicker_ratio"] is None else f"{float(r['temporal_flicker_ratio']):.3f}"
            md_lines.append(
                f"| {r['label']} | {r['sample_steps']} | {r['drop_cams']} | "
                f"{float(r['step1_lpips']):.4f} | {float(r['stepK_lpips']):.4f} | {float(r['drift_ratio']):.3f} | "
                f"{float(olp['mean']):.4f} | {fl1} | {fr} |"
            )
        md_lines.append("")

    if bench_rows:
        md_lines.append("## End-to-End Latency & Memory")
        md_lines.append("")
        md_lines.append("| Model | Device | Encoder (ms) | Steps | Gen (ms) | E2E (ms) | E2E FPS | Peak Mem (MiB) |")
        md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for b in bench_rows:
            data = b["data"]
            assert isinstance(data, dict)
            enc_stats = data.get("encoder_stats")
            enc_ms = f"{float(enc_stats['mean_ms']):.2f}" if isinstance(enc_stats, dict) else "-"
            results = data.get("results", [])
            assert isinstance(results, list)
            for res in results:
                assert isinstance(res, dict)
                e2e_ms = "-" if res.get("end_to_end_ms") is None else f"{float(res['end_to_end_ms']):.2f}"
                e2e_fps = "-" if res.get("end_to_end_fps") is None else f"{float(res['end_to_end_fps']):.1f}"
                mem = "-" if res.get("peak_memory_mb") is None else f"{float(res['peak_memory_mb']):.1f}"
                md_lines.append(
                    f"| {b['label']} | {data.get('device_name')} | {enc_ms} | {res['steps']} | "
                    f"{float(res['mean_ms']):.2f}±{float(res['std_ms']):.2f} | {e2e_ms} | {e2e_fps} | {mem} |"
                )
        md_lines.append("")

    summary_md = out_path / "summary.md"
    summary_md.write_text("\n".join(md_lines), encoding="utf-8")
    outputs["summary_md"] = summary_md
    return outputs
