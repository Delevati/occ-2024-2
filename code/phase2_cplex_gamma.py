#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
Análise de sensibilidade do parâmetro gamma do PLIM.

Usa exclusivamente os BASELINES atuais da execução:

    F:\Downloads\<AREA>\heuristic_sensitivity_v214\
        scenarios\baseline\
        optimization_parameters-<AREA>-precalc.json

Áreas:
    AL
    BA
    MT
    MG-SP-RJ
    PI-PE-CE
    RS

Não usa os cenários Monte Carlo.

Mantém fixa toda a formulação da Fase 2, variando somente gamma:

    max:
        sum_j A_j * Q_j * y_j
        -
        gamma * sum_j N_j * y_j

onde:

    A_j = real_coverage_ratio

    I_jk = mosaic_pair_overlap_ratio

Parâmetros mantidos:
    theta_sobreposicao = 0.80
    cloud_threshold = 0.40
    max_groups = 6
    exclusividade de imagens = ativa

Gamma padrão:
    0.0
    0.1
    0.2
    0.4
    0.6
    0.8
    1.0

Saídas:

    F:\Downloads\cplex_gamma_sensitivity\
        gamma_sensitivity_all_runs.csv
        gamma_sensitivity_all_runs.json
        gamma_sensitivity_by_gamma.csv
        gamma_sensitivity_transitions.csv

        results\
            <AREA>\
                gamma_0p0\
                    cplex_result.json
                gamma_0p1\
                    cplex_result.json
                ...

Uso:

    python 3-CPLEX-GAMMA-SENSITIVITY.py

Com log do solver:

    python 3-CPLEX-GAMMA-SENSITIVITY.py --solver-log

Com outros valores:

    python 3-CPLEX-GAMMA-SENSITIVITY.py \
        --gammas 0 0.1 0.2 0.3 0.4 0.5 0.6 0.8 1.0

Somente algumas áreas:

    python 3-CPLEX-GAMMA-SENSITIVITY.py \
        --areas AL PI-PE-CE RS
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import statistics
import time

from collections import defaultdict
from pathlib import Path
from typing import Any


# ============================================================
# CONFIGURAÇÃO
# ============================================================

DOWNLOAD_ROOT = Path(r"F:\Downloads")

EXPERIMENT_DIR = "heuristic_sensitivity_v214"

AREAS = (
    "AL",
    "BA",
    "MT",
    "MG-SP-RJ",
    "PI-PE-CE",
    "RS",
)

DEFAULT_GAMMAS = (
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    6.5,
    7.0,
    7.25,
    7.5,
    7.75,
    8.0,
    8.25,
    8.5,
    9.0,
    10.0,
)

THETA_SOBREPOSICAO = 0.80

CLOUD_THRESHOLD = 0.40

MAX_GROUPS = 6


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


# ============================================================
# JSON / CSV
# ============================================================

def load_json(path: Path) -> Any:

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        return json.load(f)


def dump_json(
    path: Path,
    obj: Any,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            obj,
            f,
            indent=2,
            ensure_ascii=False,
        )


def write_csv(
    path: Path,
    rows: list[dict],
) -> None:

    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fields = list(
        rows[0].keys()
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


# ============================================================
# AUXILIARES
# ============================================================

def gamma_token(
    gamma: float,
) -> str:

    text = f"{gamma:g}"

    return text.replace(
        ".",
        "p",
    )


def pair_key(
    group_a: str,
    group_b: str,
) -> str:

    return "||".join(
        sorted(
            (
                group_a,
                group_b,
            )
        )
    )


def finite(
    values,
) -> list[float]:

    out = []

    for value in values:

        if (
            value is None
            or value == ""
        ):
            continue

        try:

            x = float(
                value
            )

        except (
            TypeError,
            ValueError,
        ):

            continue

        if math.isfinite(
            x
        ):

            out.append(
                x
            )

    return out


def mean_or_none(
    values,
):

    xs = finite(
        values
    )

    if not xs:
        return None

    return statistics.mean(
        xs
    )


def std_or_none(
    values,
):

    xs = finite(
        values
    )

    if not xs:
        return None

    if len(
        xs
    ) == 1:
        return 0.0

    return statistics.stdev(
        xs
    )


# ============================================================
# COBERTURA
# ============================================================

def calculate_group_coverage(
    group: dict,
) -> float:
    """
    A_j real.

    Mantém exatamente a correção já aplicada
    no CPLEX atual.
    """

    if "real_coverage_ratio" not in group:

        raise KeyError(
            "real_coverage_ratio ausente em "
            f"{group.get('group_id')}"
        )

    return float(
        group[
            "real_coverage_ratio"
        ]
    )


# ============================================================
# PREPARAÇÃO DOS DADOS
# ============================================================

def prepare_model_data(
    optimization_params: dict,
):

    mosaic_groups = (
        optimization_params.get(
            "mosaic_groups",
            [],
        )
    )

    if not mosaic_groups:

        return [], {}

    image_catalog = (
        optimization_params.get(
            "image_catalog",
            [],
        )
    )

    image_lookup = {
        item.get("filename"): item
        for item in image_catalog
        if item.get("filename")
    }

    group_cloud_coverages = {}

    group_coverages = {}

    group_qualities = {}

    image_to_groups = defaultdict(
        list
    )

    for group in mosaic_groups:

        group_id = group[
            "group_id"
        ]

        images = list(
            group.get(
                "images",
                [],
            )
        )

        cloud_coverages = [
            float(
                image_lookup[
                    name
                ].get(
                    "cloud_coverage",
                    0.0,
                )
            )
            for name in images
            if name in image_lookup
        ]

        # Mesma definição usada no CPLEX atual:
        # N_j = maior cobertura de nuvens
        # entre as imagens componentes.
        group_cloud_coverages[
            group_id
        ] = (
            max(
                cloud_coverages
            )
            if cloud_coverages
            else 0.0
        )

        group_coverages[
            group_id
        ] = calculate_group_coverage(
            group
        )

        group_qualities[
            group_id
        ] = float(
            group.get(
                "quality_factor",
                1.0,
            )
        )

        for image_name in images:

            image_to_groups[
                image_name
            ].append(
                group_id
            )

    return mosaic_groups, {
        "group_cloud_coverages":
            group_cloud_coverages,

        "group_coverages":
            group_coverages,

        "group_qualities":
            group_qualities,

        "image_to_groups":
            image_to_groups,
    }


# ============================================================
# SOLUÇÃO PLIM PARA UM GAMMA
# ============================================================

def solve_mosaic_selection_milp(
    optimization_params: dict,
    gamma: float,
    solver_log: bool = False,
) -> dict:

    try:

        from docplex.mp.model import Model

    except ImportError as exc:

        raise RuntimeError(
            "docplex não está disponível neste Python. "
            "Execute dentro da .venv_cplex usada no projeto."
        ) from exc

    mosaic_groups, metrics = (
        prepare_model_data(
            optimization_params
        )
    )

    if not mosaic_groups:

        return {
            "status": "NO_GROUPS",
            "gamma": gamma,
            "n_candidate_groups": 0,
            "n_selected_groups": 0,
            "selected_group_ids": [],
        }

    group_cloud_coverages = (
        metrics[
            "group_cloud_coverages"
        ]
    )

    group_coverages = (
        metrics[
            "group_coverages"
        ]
    )

    group_qualities = (
        metrics[
            "group_qualities"
        ]
    )

    image_to_groups = (
        metrics[
            "image_to_groups"
        ]
    )

    # --------------------------------------------------------
    # MODELO
    # --------------------------------------------------------

    mdl = Model(
        name=(
            "mosaic_selection_"
            f"gamma_{gamma_token(gamma)}"
        )
    )

    y = {
        group["group_id"]:
            mdl.binary_var(
                name=(
                    f'y_{group["group_id"]}'
                )
            )
        for group in mosaic_groups
    }

    # --------------------------------------------------------
    # FUNÇÃO OBJETIVO
    #
    # positivo:
    #     Σ A_j Q_j y_j
    #
    # penalização:
    #     γ Σ N_j y_j
    # --------------------------------------------------------

    total_coverage_quality = (
        mdl.sum(
            group_coverages[
                group["group_id"]
            ]
            *
            group_qualities[
                group["group_id"]
            ]
            *
            y[
                group["group_id"]
            ]
            for group in mosaic_groups
        )
    )

    total_cloud_component = (
        mdl.sum(
            group_cloud_coverages[
                group["group_id"]
            ]
            *
            y[
                group["group_id"]
            ]
            for group in mosaic_groups
        )
    )

    penalty_cloud_coverage = (
        gamma
        *
        total_cloud_component
    )

    mdl.maximize(
        total_coverage_quality
        -
        penalty_cloud_coverage
    )

    # --------------------------------------------------------
    # RESTRIÇÃO DE NUVEM
    # --------------------------------------------------------

    for (
        group_id,
        cloud_coverage,
    ) in group_cloud_coverages.items():

        if (
            cloud_coverage
            >
            CLOUD_THRESHOLD
        ):

            mdl.add_constraint(
                y[
                    group_id
                ] == 0,
                ctname=(
                    "exclude_high_cloud_"
                    f"{group_id}"
                ),
            )

    # --------------------------------------------------------
    # LIMITE MÁXIMO DE MOSAICOS
    # --------------------------------------------------------

    mdl.add_constraint(
        mdl.sum(
            y[
                group_id
            ]
            for group_id in y
        )
        <= MAX_GROUPS,
        ctname="max_num_groups",
    )

    # --------------------------------------------------------
    # EXCLUSIVIDADE DE IMAGENS
    # --------------------------------------------------------

    for (
        image_name,
        groups_with_image,
    ) in image_to_groups.items():

        if (
            len(
                groups_with_image
            )
            > 1
        ):

            clean_name = (
                image_name
                .replace(
                    ".",
                    "_",
                )
                .replace(
                    "-",
                    "_",
                )[:30]
            )

            mdl.add_constraint(
                mdl.sum(
                    y[
                        group_id
                    ]
                    for group_id
                    in groups_with_image
                )
                <= 1,
                ctname=(
                    f"exclusivity_"
                    f"{clean_name}"
                ),
            )

    # --------------------------------------------------------
    # I_jk REAL
    # --------------------------------------------------------

    pair_overlap_lookup = (
        optimization_params.get(
            "mosaic_pair_overlap_ratio"
        )
    )

    if not isinstance(
        pair_overlap_lookup,
        dict,
    ):

        raise KeyError(
            "mosaic_pair_overlap_ratio "
            "ausente no PRECALC."
        )

    group_intersections = {}

    for i, group1 in enumerate(
        mosaic_groups
    ):

        g1_id = group1[
            "group_id"
        ]

        for group2 in (
            mosaic_groups[
                i + 1:
            ]
        ):

            g2_id = group2[
                "group_id"
            ]

            key = pair_key(
                g1_id,
                g2_id,
            )

            if (
                key
                not in
                pair_overlap_lookup
            ):

                raise KeyError(
                    "I_jk ausente para "
                    f"{g1_id}, {g2_id}"
                )

            intersection_value = float(
                pair_overlap_lookup[
                    key
                ]
            )

            group_intersections[
                (
                    g1_id,
                    g2_id,
                )
            ] = intersection_value

    # --------------------------------------------------------
    # SOBREPOSIÇÃO MÍNIMA
    # --------------------------------------------------------

    for (
        (
            g1_id,
            g2_id,
        ),
        intersection,
    ) in group_intersections.items():

        if (
            intersection
            <
            THETA_SOBREPOSICAO
        ):

            mdl.add_constraint(
                y[
                    g1_id
                ]
                +
                y[
                    g2_id
                ]
                <= 1,
                ctname=(
                    "min_overlap_"
                    f"{g1_id}_"
                    f"{g2_id}"
                ),
            )

    # --------------------------------------------------------
    # SOLVER
    # --------------------------------------------------------

    mdl.context.solver.log_output = (
        solver_log
    )

    mdl.context.solver.warning_level = 0

    t0 = time.perf_counter()

    solution = mdl.solve()

    solve_seconds = (
        time.perf_counter()
        - t0
    )

    if solution is None:

        return {
            "status": "NO_SOLUTION",
            "gamma": gamma,
            "solve_seconds": solve_seconds,
            "n_candidate_groups":
                len(
                    mosaic_groups
                ),
            "n_selected_groups": 0,
            "selected_group_ids": [],
        }

    # --------------------------------------------------------
    # EXTRAÇÃO DA SOLUÇÃO
    # --------------------------------------------------------

    selected = []

    selected_ids = []

    total_coverage = 0.0

    total_quality = 0.0

    total_cloud = 0.0

    total_coverage_quality_value = 0.0

    total_cloud_component_value = 0.0

    for group in mosaic_groups:

        gid = group[
            "group_id"
        ]

        if (
            solution.get_value(
                y[
                    gid
                ]
            )
            > 0.9
        ):

            selected.append(
                group
            )

            selected_ids.append(
                gid
            )

            coverage = (
                group_coverages[
                    gid
                ]
            )

            quality = (
                group_qualities[
                    gid
                ]
            )

            cloud = (
                group_cloud_coverages[
                    gid
                ]
            )

            total_coverage += (
                coverage
            )

            total_quality += (
                quality
            )

            total_cloud += (
                cloud
            )

            total_coverage_quality_value += (
                coverage
                *
                quality
            )

            total_cloud_component_value += (
                cloud
            )

    n = len(
        selected
    )

    penalty_value = (
        gamma
        *
        total_cloud_component_value
    )

    objective_reconstructed = (
        total_coverage_quality_value
        -
        penalty_value
    )

    return {
        "status": "OK",

        "gamma": gamma,

        "solve_seconds":
            solve_seconds,

        "n_candidate_groups":
            len(
                mosaic_groups
            ),

        "n_selected_groups":
            n,

        "selected_group_ids":
            selected_ids,

        "selected_groups":
            selected,

        "objective_value":
            float(
                solution.objective_value
            ),

        # Termo positivo da função objetivo:
        "coverage_quality_term":
            total_coverage_quality_value,

        # Σ N_j y_j, antes de multiplicar por gamma:
        "cloud_penalty_base":
            total_cloud_component_value,

        # gamma Σ N_j y_j:
        "cloud_penalty_value":
            penalty_value,

        "objective_reconstructed":
            objective_reconstructed,

        # Métricas auxiliares:
        "total_coverage_raw":
            total_coverage,

        "avg_cloud_coverage":
            (
                total_cloud / n
                if n
                else 0.0
            ),

        "avg_quality":
            (
                total_quality / n
                if n
                else 0.0
            ),

        "model_parameters": {
            "gamma": gamma,
            "theta_sobreposicao":
                THETA_SOBREPOSICAO,
            "cloud_threshold":
                CLOUD_THRESHOLD,
            "max_groups":
                MAX_GROUPS,
            "image_exclusivity":
                True,
            "coverage_parameter":
                "real_coverage_ratio",
            "pair_overlap_parameter":
                "mosaic_pair_overlap_ratio",
        },
    }


# ============================================================
# BASELINES
# ============================================================

def discover_baseline_inputs(
    download_root: Path,
    areas: tuple[str, ...],
) -> list[dict]:

    jobs = []

    for area in areas:

        scenario_dir = (
            download_root
            / area
            / EXPERIMENT_DIR
            / "scenarios"
            / "baseline"
        )

        precalc_path = (
            scenario_dir
            / (
                "optimization_parameters-"
                f"{area}-precalc.json"
            )
        )

        scenario_path = (
            scenario_dir
            / "scenario.json"
        )

        if not precalc_path.is_file():

            logging.error(
                "PRECALC baseline ausente "
                "para %s: %s",
                area,
                precalc_path,
            )

            continue

        scenario = {}

        if scenario_path.is_file():

            try:

                scenario = load_json(
                    scenario_path
                )

            except Exception as exc:

                logging.warning(
                    "scenario.json inválido "
                    "em %s: %s",
                    area,
                    exc,
                )

        jobs.append({
            "state":
                area,

            "scenario_id":
                scenario.get(
                    "scenario_id",
                    "baseline",
                ),

            "precalc_path":
                precalc_path,

            "scenario_path":
                (
                    scenario_path
                    if scenario_path.is_file()
                    else None
                ),

            "experiment_version":
                scenario.get(
                    "experiment_version"
                ),

            "spatial_metrics_version":
                scenario.get(
                    "spatial_metrics_version"
                ),
        })

    return jobs


# ============================================================
# LINHA DE RESULTADO
# ============================================================

def make_row(
    job: dict,
    gamma: float,
    result: dict,
    result_file: Path | None = None,
    error: str | None = None,
) -> dict:

    selected_ids = (
        result.get(
            "selected_group_ids",
            [],
        )
    )

    return {
        "state":
            job[
                "state"
            ],

        "scenario_id":
            job.get(
                "scenario_id"
            ),

        "gamma":
            gamma,

        "status":
            result.get(
                "status",
                (
                    "ERROR"
                    if error
                    else "UNKNOWN"
                ),
            ),

        "n_candidate_groups":
            result.get(
                "n_candidate_groups"
            ),

        "n_selected_groups":
            result.get(
                "n_selected_groups"
            ),

        "selected_group_ids":
            ";".join(
                selected_ids
            ),

        "selection_signature":
            "|".join(
                sorted(
                    selected_ids
                )
            ),

        "objective_value":
            result.get(
                "objective_value"
            ),

        "coverage_quality_term":
            result.get(
                "coverage_quality_term"
            ),

        "cloud_penalty_base":
            result.get(
                "cloud_penalty_base"
            ),

        "cloud_penalty_value":
            result.get(
                "cloud_penalty_value"
            ),

        "total_coverage_raw":
            result.get(
                "total_coverage_raw"
            ),

        "avg_cloud_coverage":
            result.get(
                "avg_cloud_coverage"
            ),

        "avg_quality":
            result.get(
                "avg_quality"
            ),

        "solve_seconds":
            result.get(
                "solve_seconds"
            ),

        "precalc_file":
            str(
                job[
                    "precalc_path"
                ]
            ),

        "result_file":
            (
                str(
                    result_file
                )
                if result_file
                else ""
            ),

        "error":
            error or "",
    }


# ============================================================
# RESUMO POR GAMMA
# ============================================================

def build_gamma_summary(
    rows: list[dict],
) -> list[dict]:

    grouped = defaultdict(
        list
    )

    for row in rows:

        if row.get(
            "status"
        ) != "OK":

            continue

        grouped[
            float(
                row[
                    "gamma"
                ]
            )
        ].append(
            row
        )

    summary = []

    for gamma in sorted(
        grouped
    ):

        rs = grouped[
            gamma
        ]

        summary.append({
            "gamma":
                gamma,

            "n_areas":
                len(
                    rs
                ),

            "selected_groups_mean":
                mean_or_none(
                    r[
                        "n_selected_groups"
                    ]
                    for r in rs
                ),

            "selected_groups_std":
                std_or_none(
                    r[
                        "n_selected_groups"
                    ]
                    for r in rs
                ),

            "coverage_raw_mean":
                mean_or_none(
                    r[
                        "total_coverage_raw"
                    ]
                    for r in rs
                ),

            "coverage_raw_std":
                std_or_none(
                    r[
                        "total_coverage_raw"
                    ]
                    for r in rs
                ),

            "avg_cloud_mean":
                mean_or_none(
                    r[
                        "avg_cloud_coverage"
                    ]
                    for r in rs
                ),

            "avg_cloud_std":
                std_or_none(
                    r[
                        "avg_cloud_coverage"
                    ]
                    for r in rs
                ),

            "avg_quality_mean":
                mean_or_none(
                    r[
                        "avg_quality"
                    ]
                    for r in rs
                ),

            "avg_quality_std":
                std_or_none(
                    r[
                        "avg_quality"
                    ]
                    for r in rs
                ),

            "coverage_quality_term_mean":
                mean_or_none(
                    r[
                        "coverage_quality_term"
                    ]
                    for r in rs
                ),

            "cloud_penalty_base_mean":
                mean_or_none(
                    r[
                        "cloud_penalty_base"
                    ]
                    for r in rs
                ),

            "objective_mean":
                mean_or_none(
                    r[
                        "objective_value"
                    ]
                    for r in rs
                ),

            "solve_seconds_mean":
                mean_or_none(
                    r[
                        "solve_seconds"
                    ]
                    for r in rs
                ),
        })

    return summary


# ============================================================
# TRANSIÇÕES DA SOLUÇÃO
# ============================================================

def build_transition_table(
    rows: list[dict],
) -> list[dict]:
    """
    Mostra para cada área quando o conjunto selecionado
    muda em relação ao gamma anterior.

    Isso será especialmente útil para escolher gamma.
    """

    by_state = defaultdict(
        list
    )

    for row in rows:

        if row.get(
            "status"
        ) == "OK":

            by_state[
                row[
                    "state"
                ]
            ].append(
                row
            )

    out = []

    for state, rs in sorted(
        by_state.items()
    ):

        rs = sorted(
            rs,
            key=lambda x: float(
                x[
                    "gamma"
                ]
            ),
        )

        previous_signature = None

        previous_gamma = None

        for row in rs:

            signature = row[
                "selection_signature"
            ]

            changed = (
                previous_signature
                is not None
                and
                signature
                != previous_signature
            )

            out.append({
                "state":
                    state,

                "gamma":
                    row[
                        "gamma"
                    ],

                "previous_gamma":
                    previous_gamma,

                "selection_changed":
                    (
                        changed
                        if previous_signature
                        is not None
                        else False
                    ),

                "n_selected_groups":
                    row[
                        "n_selected_groups"
                    ],

                "selected_group_ids":
                    row[
                        "selected_group_ids"
                    ],

                "total_coverage_raw":
                    row[
                        "total_coverage_raw"
                    ],

                "avg_cloud_coverage":
                    row[
                        "avg_cloud_coverage"
                    ],

                "avg_quality":
                    row[
                        "avg_quality"
                    ],

                "coverage_quality_term":
                    row[
                        "coverage_quality_term"
                    ],

                "cloud_penalty_base":
                    row[
                        "cloud_penalty_base"
                    ],

                "objective_value":
                    row[
                        "objective_value"
                    ],
            })

            previous_signature = (
                signature
            )

            previous_gamma = (
                row[
                    "gamma"
                ]
            )

    return out


# ============================================================
# CLI
# ============================================================

def parse_args():

    p = argparse.ArgumentParser(
        description=(
            "Análise de sensibilidade de gamma "
            "nos seis baselines atuais."
        )
    )

    p.add_argument(
        "--download-root",
        type=Path,
        default=DOWNLOAD_ROOT,
    )

    p.add_argument(
        "--areas",
        nargs="*",
        default=list(
            AREAS
        ),
        choices=AREAS,
    )

    p.add_argument(
        "--gammas",
        nargs="*",
        type=float,
        default=list(
            DEFAULT_GAMMAS
        ),
    )

    p.add_argument(
        "--solver-log",
        action="store_true",
    )

    return p.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    areas = tuple(
        args.areas
    )

    gammas = sorted(
        set(
            float(
                x
            )
            for x in args.gammas
        )
    )

    if not gammas:

        raise ValueError(
            "Nenhum gamma informado."
        )

    if any(
        gamma < 0
        for gamma in gammas
    ):

        raise ValueError(
            "Gamma deve ser >= 0."
        )

    jobs = discover_baseline_inputs(
        args.download_root,
        areas,
    )

    logging.info(
        "============================================================"
    )

    logging.info(
        "SENSIBILIDADE DE GAMMA"
    )

    logging.info(
        "============================================================"
    )

    logging.info(
        "Áreas encontradas: %d/%d",
        len(
            jobs
        ),
        len(
            areas
        ),
    )

    logging.info(
        "Gammas: %s",
        ", ".join(
            f"{g:g}"
            for g in gammas
        ),
    )

    logging.info(
        "Execuções previstas: %d",
        len(
            jobs
        )
        *
        len(
            gammas
        ),
    )

    output_root = (
        args.download_root
        / "cplex_gamma_sensitivity"
    )

    all_rows = []

    total_runs = (
        len(
            jobs
        )
        *
        len(
            gammas
        )
    )

    run_index = 0

    # --------------------------------------------------------
    # Carrega cada baseline UMA vez e varia somente gamma.
    # --------------------------------------------------------

    for job in jobs:

        state = job[
            "state"
        ]

        logging.info(
            ""
        )

        logging.info(
            "ÁREA %s",
            state,
        )

        try:

            optimization_params = load_json(
                job[
                    "precalc_path"
                ]
            )

        except Exception as exc:

            logging.exception(
                "Erro lendo baseline de %s",
                state,
            )

            for gamma in gammas:

                run_index += 1

                all_rows.append(
                    make_row(
                        job=job,
                        gamma=gamma,
                        result={},
                        error=(
                            f"{type(exc).__name__}: "
                            f"{exc}"
                        ),
                    )
                )

            continue

        # ----------------------------------------------------
        # Validação básica da instância antes de resolver.
        # ----------------------------------------------------

        if (
            "mosaic_pair_overlap_ratio"
            not in optimization_params
        ):

            raise KeyError(
                f"{state}: "
                "mosaic_pair_overlap_ratio "
                "ausente no baseline."
            )

        for group in optimization_params.get(
            "mosaic_groups",
            [],
        ):

            if (
                "real_coverage_ratio"
                not in group
            ):

                raise KeyError(
                    f"{state}: "
                    "real_coverage_ratio "
                    "ausente em "
                    f"{group.get('group_id')}"
                )

        # ----------------------------------------------------
        # Gamma
        # ----------------------------------------------------

        for gamma in gammas:

            run_index += 1

            logging.info(
                "[%d/%d] %s | gamma=%.3f",
                run_index,
                total_runs,
                state,
                gamma,
            )

            result_path = (
                output_root
                / "results"
                / state
                / (
                    "gamma_"
                    f"{gamma_token(gamma)}"
                )
                / "cplex_result.json"
            )

            try:

                result = (
                    solve_mosaic_selection_milp(
                        optimization_params=(
                            optimization_params
                        ),
                        gamma=gamma,
                        solver_log=(
                            args.solver_log
                        ),
                    )
                )

                result["state"] = (
                    state
                )

                result["scenario_id"] = (
                    job.get(
                        "scenario_id",
                        "baseline",
                    )
                )

                result["precalc_file"] = str(
                    job[
                        "precalc_path"
                    ]
                )

                dump_json(
                    result_path,
                    result,
                )

                row = make_row(
                    job=job,
                    gamma=gamma,
                    result=result,
                    result_file=(
                        result_path
                    ),
                )

                all_rows.append(
                    row
                )

                logging.info(
                    "  %s | "
                    "selected=%s | "
                    "coverage=%.6f | "
                    "cloud=%.6f | "
                    "quality=%.6f | "
                    "obj=%.6f",
                    result[
                        "status"
                    ],
                    result.get(
                        "n_selected_groups",
                        0,
                    ),
                    result.get(
                        "total_coverage_raw",
                        0.0,
                    ),
                    result.get(
                        "avg_cloud_coverage",
                        0.0,
                    ),
                    result.get(
                        "avg_quality",
                        0.0,
                    ),
                    result.get(
                        "objective_value",
                        0.0,
                    ),
                )

            except Exception as exc:

                logging.exception(
                    "Erro em %s gamma=%s",
                    state,
                    gamma,
                )

                all_rows.append(
                    make_row(
                        job=job,
                        gamma=gamma,
                        result={},
                        error=(
                            f"{type(exc).__name__}: "
                            f"{exc}"
                        ),
                    )
                )

    # ========================================================
    # RESULTADOS CONSOLIDADOS
    # ========================================================

    all_runs_csv = (
        output_root
        / "gamma_sensitivity_all_runs.csv"
    )

    all_runs_json = (
        output_root
        / "gamma_sensitivity_all_runs.json"
    )

    summary_csv = (
        output_root
        / "gamma_sensitivity_by_gamma.csv"
    )

    transitions_csv = (
        output_root
        / "gamma_sensitivity_transitions.csv"
    )

    write_csv(
        all_runs_csv,
        all_rows,
    )

    dump_json(
        all_runs_json,
        all_rows,
    )

    gamma_summary = (
        build_gamma_summary(
            all_rows
        )
    )

    write_csv(
        summary_csv,
        gamma_summary,
    )

    transitions = (
        build_transition_table(
            all_rows
        )
    )

    write_csv(
        transitions_csv,
        transitions,
    )

    errors = sum(
        row[
            "status"
        ] == "ERROR"
        for row in all_rows
    )

    changed = sum(
        bool(
            row.get(
                "selection_changed"
            )
        )
        for row in transitions
    )

    logging.info(
        ""
    )

    logging.info(
        "============================================================"
    )

    logging.info(
        "CONCLUÍDO"
    )

    logging.info(
        "============================================================"
    )

    logging.info(
        "Execuções: %d",
        len(
            all_rows
        ),
    )

    logging.info(
        "Erros: %d",
        errors,
    )

    logging.info(
        "Mudanças de solução entre gammas consecutivos: %d",
        changed,
    )

    logging.info(
        "Resultados: %s",
        all_runs_csv,
    )

    logging.info(
        "Resumo por gamma: %s",
        summary_csv,
    )

    logging.info(
        "Transições: %s",
        transitions_csv,
    )

    if errors:

        raise SystemExit(
            2
        )


if __name__ == "__main__":
    main()