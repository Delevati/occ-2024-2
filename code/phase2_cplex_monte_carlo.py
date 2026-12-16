#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Executa a Fase 2 (CPLEX) exclusivamente sobre os cenários Monte Carlo gerados por
2.1.2-main-greedy-sensitivity-ready.py / experimento 2.1.4-sensitivity-v2-85target.

Fonte dos dados:
    F:\Downloads\<AREA>\heuristic_sensitivity_v214\scenarios\monte_carlo\...

Áreas válidas, exatamente como na heurística atual:
    AL, BA, MT, MG-SP-RJ, PI-PE-CE, RS

Não processa baseline, central_threshold ou deterministic_cloud.
Não cria combinações alternativas de gamma/exclusividade.
Mantém a formulação atual de code/3-CPLEX.py:
    gamma = 0.0
    exclusividade de imagem = ativa
    theta_sobreposicao = 0.80
    cloud_threshold = 0.40
    max_groups = 6

Saídas:
    F:\Downloads\cplex_monte_carlo\cplex_monte_carlo_all_runs.csv
    F:\Downloads\cplex_monte_carlo\cplex_monte_carlo_summary.csv
    F:\Downloads\cplex_monte_carlo\cplex_monte_carlo_all_runs.json
    F:\Downloads\cplex_monte_carlo\results\<AREA>\<scenario_id>\cplex_result.json
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

DOWNLOAD_ROOT = Path(r"F:\Downloads")
EXPERIMENT_DIR = "heuristic_sensitivity_v214"
AREAS = ("AL", "BA", "MT", "MG-SP-RJ", "PI-PE-CE", "RS")

GAMMA = 0.5
THETA_SOBREPOSICAO = 0.80
CLOUD_THRESHOLD = 0.40
MAX_GROUPS = 6

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def calculate_group_coverage(group: dict) -> float:
    return float(group["real_coverage_ratio"])



def prepare_model_data(optimization_params: dict):
    mosaic_groups = optimization_params.get("mosaic_groups", [])
    if not mosaic_groups:
        return [], {}

    image_catalog = optimization_params.get("image_catalog", [])
    image_lookup = {
        item.get("filename"): item
        for item in image_catalog
        if item.get("filename")
    }

    group_cloud_coverages = {}
    group_coverages = {}
    group_qualities = {}
    image_to_groups = defaultdict(list)

    for group in mosaic_groups:
        group_id = group["group_id"]
        images = list(group.get("images", []))

        cloud_coverages = [
            float(image_lookup[name].get("cloud_coverage", 0.0))
            for name in images
            if name in image_lookup
        ]
        group_cloud_coverages[group_id] = max(cloud_coverages) if cloud_coverages else 0.0
        group_coverages[group_id] = calculate_group_coverage(group)
        group_qualities[group_id] = float(group.get("quality_factor", 1.0))

        for image_name in images:
            image_to_groups[image_name].append(group_id)

    return mosaic_groups, {
        "group_cloud_coverages": group_cloud_coverages,
        "group_coverages": group_coverages,
        "group_qualities": group_qualities,
        "image_to_groups": image_to_groups,
    }


def solve_mosaic_selection_milp(optimization_params: dict, solver_log: bool = False) -> dict:
    try:
        from docplex.mp.model import Model
    except ImportError as exc:
        raise RuntimeError(
            "docplex não está disponível neste Python. Execute dentro da .venv_cplex usada no projeto."
        ) from exc

    mosaic_groups, metrics = prepare_model_data(optimization_params)
    if not mosaic_groups:
        return {
            "status": "NO_GROUPS",
            "n_candidate_groups": 0,
            "n_selected_groups": 0,
            "selected_group_ids": [],
        }

    group_cloud_coverages = metrics["group_cloud_coverages"]
    group_coverages = metrics["group_coverages"]
    group_qualities = metrics["group_qualities"]
    image_to_groups = metrics["image_to_groups"]

    mdl = Model(name="mosaic_selection_optimization")
    y = {
        group["group_id"]: mdl.binary_var(name=f'y_{group["group_id"]}')
        for group in mosaic_groups
    }

    total_coverage_quality = mdl.sum(
        group_coverages[group["group_id"]]
        * group_qualities[group["group_id"]]
        * y[group["group_id"]]
        for group in mosaic_groups
    )
    penalty_cloud_coverage = GAMMA * mdl.sum(
        group_cloud_coverages[group["group_id"]] * y[group["group_id"]]
        for group in mosaic_groups
    )
    mdl.maximize(total_coverage_quality - penalty_cloud_coverage)

    # Mesmas restrições do 3-CPLEX.py atual.
    for group_id, cloud_coverage in group_cloud_coverages.items():
        if cloud_coverage > CLOUD_THRESHOLD:
            mdl.add_constraint(y[group_id] == 0, ctname=f"exclude_high_cloud_{group_id}")

    mdl.add_constraint(
        mdl.sum(y[group_id] for group_id in y) <= MAX_GROUPS,
        ctname="max_num_groups",
    )

    for image_name, groups_with_image in image_to_groups.items():
        if len(groups_with_image) > 1:
            clean_name = image_name.replace(".", "_").replace("-", "_")[:30]
            mdl.add_constraint(
                mdl.sum(y[group_id] for group_id in groups_with_image) <= 1,
                ctname=f"exclusivity_{clean_name}",
            )

    pair_overlap_lookup = optimization_params.get(
        "mosaic_pair_overlap_ratio"
    )

    if not isinstance(pair_overlap_lookup, dict):
        raise KeyError(
            "mosaic_pair_overlap_ratio ausente no arquivo PRECALC."
        )

    group_intersections = {}

    for i, group1 in enumerate(mosaic_groups):
        g1_id = group1["group_id"]

        for group2 in mosaic_groups[i + 1:]:
            g2_id = group2["group_id"]

            pair_id = "||".join(
                sorted((g1_id, g2_id))
            )

            if pair_id not in pair_overlap_lookup:
                raise KeyError(
                    f"I_jk ausente para o par {g1_id}, {g2_id}"
                )

            intersection_value = float(
                pair_overlap_lookup[pair_id]
            )

            group_intersections[
                (g1_id, g2_id)
            ] = intersection_value

    for (g1_id, g2_id), intersection in group_intersections.items():
        if intersection < THETA_SOBREPOSICAO:
            mdl.add_constraint(
                y[g1_id] + y[g2_id] <= 1,
                ctname=f"min_overlap_{g1_id}_{g2_id}",
            )

    mdl.context.solver.log_output = solver_log
    mdl.context.solver.warning_level = 0

    t0 = time.perf_counter()
    solution = mdl.solve()
    solve_seconds = time.perf_counter() - t0

    if solution is None:
        return {
            "status": "NO_SOLUTION",
            "solve_seconds": solve_seconds,
            "n_candidate_groups": len(mosaic_groups),
            "n_selected_groups": 0,
            "selected_group_ids": [],
        }

    selected = []
    selected_ids = []
    total_coverage = 0.0
    total_cloud = 0.0
    total_quality = 0.0

    for group in mosaic_groups:
        gid = group["group_id"]
        if solution.get_value(y[gid]) > 0.9:
            selected.append(group)
            selected_ids.append(gid)
            total_coverage += group_coverages[gid]
            total_cloud += group_cloud_coverages.get(gid, 0.0)
            total_quality += group_qualities.get(gid, 1.0)

    n = len(selected)
    return {
        "status": "OK",
        "solve_seconds": solve_seconds,
        "n_candidate_groups": len(mosaic_groups),
        "n_selected_groups": n,
        "selected_group_ids": selected_ids,
        "selected_groups": selected,
        "objective_value": float(solution.objective_value),
        "total_coverage_raw": total_coverage,
        "avg_cloud_coverage": total_cloud / n if n else 0.0,
        "avg_quality": total_quality / n if n else 0.0,
        "model_parameters": {
            "gamma": GAMMA,
            "theta_sobreposicao": THETA_SOBREPOSICAO,
            "cloud_threshold": CLOUD_THRESHOLD,
            "max_groups": MAX_GROUPS,
            "image_exclusivity": True,
        },
    }


def discover_monte_carlo_inputs(download_root: Path) -> list[dict]:
    jobs = []

    for area in AREAS:
        mc_root = download_root / area / EXPERIMENT_DIR / "scenarios" / "monte_carlo"
        if not mc_root.is_dir():
            logging.error("Pasta Monte Carlo não encontrada para %s: %s", area, mc_root)
            continue

        pattern = f"optimization_parameters-{area}-precalc.json"
        for precalc_path in sorted(mc_root.rglob(pattern), key=lambda p: str(p).lower()):
            scenario_path = precalc_path.parent / "scenario.json"
            if not scenario_path.is_file():
                logging.error("scenario.json ausente: %s", scenario_path)
                continue

            try:
                scenario = load_json(scenario_path)
            except Exception as exc:
                logging.error("scenario.json inválido %s: %s", scenario_path, exc)
                continue

            # Blindagem: este script executa SOMENTE Monte Carlo.
            if scenario.get("kind") != "monte_carlo_uniform":
                continue

            state = str(scenario.get("state", area)).upper()
            if state != area:
                logging.error(
                    "Estado divergente no cenário %s: pasta=%s, scenario.json=%s",
                    precalc_path.parent,
                    area,
                    state,
                )
                continue

            jobs.append({
                "state": area,
                "scenario_id": scenario.get("scenario_id", precalc_path.parent.name),
                "attribute": scenario.get("attribute"),
                "amplitude_pp": scenario.get("amplitude_pp"),
                "rep": scenario.get("rep"),
                "seed": scenario.get("seed"),
                "experiment_version": scenario.get("experiment_version"),
                "spatial_metrics_version": scenario.get("spatial_metrics_version"),
                "precalc_path": precalc_path,
                "scenario_path": scenario_path,
            })

    return jobs


def make_row(job: dict, result: dict, result_file: Path | None = None, error: str | None = None) -> dict:
    return {
        "state": job["state"],
        "scenario_id": job["scenario_id"],
        "attribute": job.get("attribute"),
        "amplitude_pp": job.get("amplitude_pp"),
        "rep": job.get("rep"),
        "seed": job.get("seed"),
        "status": result.get("status", "ERROR" if error else "UNKNOWN"),
        "n_candidate_groups": result.get("n_candidate_groups"),
        "n_selected_groups": result.get("n_selected_groups"),
        "selected_group_ids": ";".join(result.get("selected_group_ids", [])),
        "objective_value": result.get("objective_value"),
        "total_coverage_raw": result.get("total_coverage_raw"),
        "avg_cloud_coverage": result.get("avg_cloud_coverage"),
        "avg_quality": result.get("avg_quality"),
        "solve_seconds": result.get("solve_seconds"),
        "precalc_file": str(job["precalc_path"]),
        "scenario_file": str(job["scenario_path"]),
        "result_file": str(result_file) if result_file else "",
        "error": error or "",
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def finite(values):
    out = []
    for v in values:
        if v is None or v == "":
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            out.append(x)
    return out


def mean_or_none(values):
    xs = finite(values)
    return statistics.mean(xs) if xs else None


def std_or_none(values):
    xs = finite(values)
    return statistics.stdev(xs) if len(xs) > 1 else (0.0 if xs else None)


def build_summary(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        if row.get("status") not in {"OK", "SKIPPED_EXISTS"}:
            continue
        key = (row["state"], row["attribute"], float(row["amplitude_pp"]))
        groups[key].append(row)

    summary = []
    for (state, attribute, amplitude_pp), rs in sorted(groups.items()):
        summary.append({
            "state": state,
            "attribute": attribute,
            "amplitude_pp": amplitude_pp,
            "n": len(rs),
            "selected_groups_mean": mean_or_none(r["n_selected_groups"] for r in rs),
            "selected_groups_std": std_or_none(r["n_selected_groups"] for r in rs),
            "objective_mean": mean_or_none(r["objective_value"] for r in rs),
            "objective_std": std_or_none(r["objective_value"] for r in rs),
            "coverage_raw_mean": mean_or_none(r["total_coverage_raw"] for r in rs),
            "coverage_raw_std": std_or_none(r["total_coverage_raw"] for r in rs),
            "avg_cloud_mean": mean_or_none(r["avg_cloud_coverage"] for r in rs),
            "avg_cloud_std": std_or_none(r["avg_cloud_coverage"] for r in rs),
            "avg_quality_mean": mean_or_none(r["avg_quality"] for r in rs),
            "avg_quality_std": std_or_none(r["avg_quality"] for r in rs),
            "solve_seconds_mean": mean_or_none(r["solve_seconds"] for r in rs),
            "solve_seconds_std": std_or_none(r["solve_seconds"] for r in rs),
        })
    return summary


def parse_args():
    p = argparse.ArgumentParser(
        description="Executa o CPLEX atual somente nos cenários Monte Carlo da heuristic_sensitivity_v214."
    )
    p.add_argument("--download-root", type=Path, default=DOWNLOAD_ROOT)
    p.add_argument("--dry-run", action="store_true", help="Valida e inventaria inputs; não chama o CPLEX.")
    p.add_argument("--overwrite", action="store_true", help="Recalcula resultados já existentes.")
    p.add_argument("--solver-log", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="Limita cenários para teste controlado.")
    return p.parse_args()


def main():
    a = parse_args()
    jobs = discover_monte_carlo_inputs(a.download_root)
    if a.limit is not None:
        jobs = jobs[: max(0, a.limit)]

    logging.info("=== CPLEX MONTE CARLO ===")
    logging.info("Raiz: %s", a.download_root)
    logging.info("Áreas: %s", ", ".join(AREAS))
    logging.info("Cenários Monte Carlo encontrados: %d", len(jobs))

    by_state = defaultdict(int)
    by_attribute = defaultdict(int)
    for job in jobs:
        by_state[job["state"]] += 1
        by_attribute[job["attribute"]] += 1
    for state in AREAS:
        logging.info("  %s: %d", state, by_state[state])
    logging.info("  cloud_coverage: %d", by_attribute["cloud_coverage"])
    logging.info("  valid_pixels_percentage: %d", by_attribute["valid_pixels_percentage"])

    output_root = a.download_root / "cplex_monte_carlo"
    rows = []

    if a.dry_run:
        for job in jobs:
            try:
                data = load_json(job["precalc_path"])
                rows.append(make_row(job, {
                    "status": "DRY_RUN_OK",
                    "n_candidate_groups": len(data.get("mosaic_groups", [])),
                    "n_selected_groups": None,
                    "selected_group_ids": [],
                }))
            except Exception as exc:
                rows.append(make_row(job, {}, error=f"{type(exc).__name__}: {exc}"))

        write_csv(output_root / "cplex_monte_carlo_dry_run.csv", rows)
        dump_json(output_root / "cplex_monte_carlo_dry_run.json", rows)
        errors = sum(r["status"] != "DRY_RUN_OK" for r in rows)
        logging.info("Dry-run concluído: %d inputs | %d erros", len(rows), errors)
        if errors:
            raise SystemExit(2)
        return

    for i, job in enumerate(jobs, 1):
        logging.info("[%d/%d] %s | %s", i, len(jobs), job["state"], job["scenario_id"])
        result_path = (
            output_root
            / "results"
            / job["state"]
            / job["scenario_id"]
            / "cplex_result.json"
        )

        if result_path.is_file() and not a.overwrite:
            try:
                result = load_json(result_path)
                result["status"] = "SKIPPED_EXISTS"
                rows.append(make_row(job, result, result_path))
                continue
            except Exception:
                logging.warning("Resultado existente inválido; recalculando %s", result_path)

        try:
            params = load_json(job["precalc_path"])
            result = solve_mosaic_selection_milp(params, solver_log=a.solver_log)
            result_doc = {
                "state": job["state"],
                "scenario_id": job["scenario_id"],
                "attribute": job["attribute"],
                "amplitude_pp": job["amplitude_pp"],
                "rep": job["rep"],
                "seed": job["seed"],
                "experiment_version": job["experiment_version"],
                "spatial_metrics_version": job["spatial_metrics_version"],
                "input_file": str(job["precalc_path"]),
                **result,
            }
            dump_json(result_path, result_doc)
            rows.append(make_row(job, result, result_path))
        except Exception as exc:
            logging.exception("Falha em %s", job["scenario_id"])
            rows.append(make_row(job, {}, error=f"{type(exc).__name__}: {exc}"))

        # checkpoint após cada cenário
        write_csv(output_root / "cplex_monte_carlo_all_runs.csv", rows)
        dump_json(output_root / "cplex_monte_carlo_all_runs.json", rows)

    summary = build_summary(rows)
    write_csv(output_root / "cplex_monte_carlo_all_runs.csv", rows)
    write_csv(output_root / "cplex_monte_carlo_summary.csv", summary)
    dump_json(output_root / "cplex_monte_carlo_all_runs.json", rows)
    dump_json(output_root / "cplex_monte_carlo_summary.json", summary)

    errors = sum(r["status"] not in {"OK", "SKIPPED_EXISTS"} for r in rows)
    logging.info("=== CONCLUÍDO ===")
    logging.info("Execuções registradas: %d", len(rows))
    logging.info("Erros: %d", errors)
    logging.info("Tabela detalhada: %s", output_root / "cplex_monte_carlo_all_runs.csv")
    logging.info("Tabela final agregada: %s", output_root / "cplex_monte_carlo_summary.csv")

    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
