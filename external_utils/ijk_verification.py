#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Corrige/enriquece as saídas já geradas pela heurística 2.1.4,
calculando a sobreposição espacial REAL I_{j,k} entre mosaicos.

IMPORTANTE
----------
Este script é apenas uma ferramenta de correção das saídas já existentes.

Metodologicamente, I_{j,k} pertence à instância gerada pela Fase 1
e deve ser calculado pela própria heurística. Depois desta recuperação
das execuções existentes, a função correspondente deve permanecer
incorporada ao código definitivo da heurística.

O script NÃO:
- reroda a heurística gulosa;
- altera a composição dos mosaicos;
- altera os cenários Monte Carlo;
- altera nuvens;
- altera pixels válidos;
- altera real_coverage_ratio;
- altera estimated_coverage;
- executa o CPLEX.

O script:
1. percorre:
      AL, BA, MT, MG-SP-RJ, PI-PE-CE, RS

2. usa:
      F:\\Downloads\\<AREA>\\heuristic_sensitivity_v214\\base\\
          preprocessed_catalog.json

3. localiza recursivamente:
      optimization_parameters-<AREA>-precalc.json

4. reconstrói a geometria real de cada mosaico usando as imagens
   que já permaneceram em group["images"];

5. valida essa geometria contra o real_coverage_ratio já existente;

6. calcula para todos os pares:

      I_jk = area(M_j ∩ M_k) / area(AOI)

7. salva no mesmo PRECALC:

      "mosaic_pair_overlap_ratio": {
          "mosaic_1||mosaic_2": 0.934...
      }

8. usa caches compartilhados entre os cenários da mesma área;

9. paraleliza somente as interseções geométricas novas.

Dependências:
    geopandas
    shapely
    pyproj

Exemplos
--------

Validar tudo sem alterar arquivos:

    python fix_mosaic_ijk_all.py --dry-run

Executar normalmente:

    python fix_mosaic_ijk_all.py

Executar criando backup dos arquivos ainda não corrigidos:

    python fix_mosaic_ijk_all.py --backup

Somente MG-SP-RJ:

    python fix_mosaic_ijk_all.py --areas MG-SP-RJ

Controlar workers:

    python fix_mosaic_ijk_all.py --workers 12

ATENÇÃO:
Se estiver retomando uma execução interrompida, NÃO use --force.
Os PRECALCs já corrigidos serão automaticamente pulados.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import shutil
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path
from typing import Any

import geopandas as gpd
import pyproj

from shapely.geometry import box
from shapely.ops import transform as shapely_transform
from shapely.ops import unary_union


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

DEFAULT_AOI_ROOT = Path(
    r"E:\5.coverage_otimization\occ-2024-2\code\APA-input\recapture"
)

AOIS = {
    "AL": (
        DEFAULT_AOI_ROOT
        / "AL"
        / "multi-polygon-reproj.shp",
    ),

    "BA": (
        DEFAULT_AOI_ROOT
        / "BA"
        / "ucs_bahia_31984.shp",
    ),

    "MT": (
        DEFAULT_AOI_ROOT
        / "MT"
        / "ucs_pantanal_mt_31981.shp",

        DEFAULT_AOI_ROOT
        / "MT"
        / "ucs_pantanal_mg_31981.shp",

        DEFAULT_AOI_ROOT
        / "MG"
        / "ucs_pantanal_mg_31981.shp",
    ),

    "MG-SP-RJ": (
        DEFAULT_AOI_ROOT
        / "MG-SP-RJ"
        / "APA_Mantiqueira_mgrjsp_31983.shp",
    ),

    "PI-PE-CE": (
        DEFAULT_AOI_ROOT
        / "PI-PE-CE"
        / "ucs_pe-pi-ce_31984.shp",
    ),

    "RS": (
        DEFAULT_AOI_ROOT
        / "RS"
        / "ibirapuita_31982.shp",
    ),
}


PAIR_METRICS_VERSION = "real-mosaic-intersection-v1"

# Deve bater praticamente exatamente com o A_j real
# já salvo pela heurística.
REAL_COVERAGE_TOLERANCE = 1e-8


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


# ============================================================
# JSON
# ============================================================

def load_json(path: Path) -> Any:
    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def dump_json_atomic(
    path: Path,
    obj: Any,
) -> None:
    """
    Escrita atômica.

    O arquivo original só é substituído depois que o JSON
    temporário foi completamente escrito.
    """

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    with tmp.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            obj,
            f,
            indent=2,
            ensure_ascii=False,
        )

    tmp.replace(path)


# ============================================================
# IDENTIFICADORES / CHAVES
# ============================================================

def pair_key(
    group_a: str,
    group_b: str,
) -> str:
    """
    Chave canônica para I_jk.
    """

    return "||".join(
        sorted(
            (
                group_a,
                group_b,
            )
        )
    )


def composition_key(
    group: dict,
) -> tuple[str, ...]:
    """
    Representa unicamente uma composição de mosaico.

    Se a mesma combinação de imagens aparecer em centenas
    de cenários Monte Carlo, sua geometria é calculada uma
    única vez.
    """

    return tuple(
        sorted(
            group.get(
                "images",
                [],
            )
        )
    )


def canonical_composition_pair(
    comp_a: tuple[str, ...],
    comp_b: tuple[str, ...],
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
]:
    """
    Chave canônica de um par de composições.
    """

    if comp_a <= comp_b:
        return comp_a, comp_b

    return comp_b, comp_a


# ============================================================
# AOI
# ============================================================

def resolve_aoi(
    area: str,
    experiment_root: Path,
) -> Path:
    """
    Prioridade:

    1. AOI registrada no base_manifest.json da execução;
    2. caminhos conhecidos da heurística atual.
    """

    manifest_path = (
        experiment_root
        / "base"
        / "base_manifest.json"
    )

    if manifest_path.is_file():

        try:

            manifest = load_json(
                manifest_path
            )

            saved_aoi = manifest.get(
                "aoi"
            )

            if saved_aoi:

                candidate = Path(
                    saved_aoi
                )

                if candidate.is_file():
                    return candidate

                logging.warning(
                    "%s: AOI registrada no manifesto "
                    "não existe mais: %s",
                    area,
                    candidate,
                )

        except Exception as exc:

            logging.warning(
                "%s: erro lendo base_manifest.json: %s",
                area,
                exc,
            )

    candidates = AOIS.get(
        area,
        (),
    )

    for candidate in candidates:

        if candidate.is_file():
            return candidate

    tested = "\n".join(
        str(p)
        for p in candidates
    )

    raise FileNotFoundError(
        f"AOI não encontrada para {area}.\n"
        f"Caminhos testados:\n{tested}"
    )


def load_aoi(
    path: Path,
):
    """
    Carrega a AOI no mesmo CRS utilizado no experimento.
    """

    gdf = gpd.read_file(
        path
    )

    if gdf.empty:
        raise ValueError(
            f"AOI vazia: {path}"
        )

    if gdf.crs is None:
        raise ValueError(
            f"AOI sem CRS: {path}"
        )

    if hasattr(
        gdf,
        "union_all",
    ):
        geom = gdf.union_all()
    else:
        geom = gdf.unary_union

    if (
        geom is None
        or geom.is_empty
    ):
        raise ValueError(
            f"AOI sem geometria: {path}"
        )

    if not geom.is_valid:

        geom = geom.buffer(
            0
        )

    if (
        geom.is_empty
        or geom.area <= 0
    ):
        raise ValueError(
            f"Área inválida da AOI: {path}"
        )

    return gdf, geom


# ============================================================
# FOOTPRINT DAS IMAGENS
# ============================================================

def image_geom_in_aoi_crs(
    image_name: str,
    base_lookup: dict[str, dict],
    aoi_crs,
):
    """
    Replica a reconstrução espacial usada pela heurística.

    A geometria é obtida de:

        bounds
        CRS

    do preprocessed_catalog.json.

    Depois é reprojetada para o CRS da AOI.
    """

    item = base_lookup.get(
        image_name
    )

    if item is None:

        raise KeyError(
            "Imagem ausente no "
            "preprocessed_catalog.json: "
            f"{image_name}"
        )

    bounds = item.get(
        "bounds"
    )

    image_crs = item.get(
        "crs"
    )

    if not isinstance(
        bounds,
        dict,
    ):

        raise ValueError(
            f"Bounds inválidos: {image_name}"
        )

    if not image_crs:

        raise ValueError(
            f"CRS ausente: {image_name}"
        )

    required = (
        "left",
        "bottom",
        "right",
        "top",
    )

    for field in required:

        if field not in bounds:

            raise ValueError(
                f"{image_name}: "
                f"bounds['{field}'] ausente"
            )

    geom = box(
        float(
            bounds["left"]
        ),
        float(
            bounds["bottom"]
        ),
        float(
            bounds["right"]
        ),
        float(
            bounds["top"]
        ),
    )

    src_crs = pyproj.CRS.from_user_input(
        image_crs
    )

    dst_crs = pyproj.CRS.from_user_input(
        aoi_crs
    )

    if src_crs != dst_crs:

        transformer = pyproj.Transformer.from_crs(
            src_crs,
            dst_crs,
            always_xy=True,
        )

        geom = shapely_transform(
            transformer.transform,
            geom,
        )

    if not geom.is_valid:

        geom = geom.buffer(
            0
        )

    if (
        geom.is_empty
        or geom.area <= 0
    ):

        raise ValueError(
            "Footprint inválido após "
            f"transformação: {image_name}"
        )

    return geom


# ============================================================
# GEOMETRIA REAL DO MOSAICO
# ============================================================

def build_mosaic_union(
    group: dict,
    base_lookup: dict[str, dict],
    aoi_crs,
    aoi_geom,
    image_geom_cache: dict[str, Any],
    mosaic_geom_cache: dict[
        tuple[str, ...],
        Any,
    ],
):
    """
    Reconstrói:

        M_j = union_i (F_i ∩ A)

    usando exatamente group["images"] do PRECALC.

    Importante:
    NÃO executamos novamente a lógica gulosa.
    NÃO executamos novamente filter_overlap.

    O arquivo PRECALC já contém a composição final do mosaico.
    """

    comp = composition_key(
        group
    )

    if not comp:

        raise ValueError(
            f"{group.get('group_id')}: "
            "mosaico sem imagens"
        )

    if comp in mosaic_geom_cache:

        return mosaic_geom_cache[
            comp
        ]

    clipped_geometries = []

    for image_name in comp:

        if image_name not in image_geom_cache:

            image_geom_cache[
                image_name
            ] = image_geom_in_aoi_crs(
                image_name=image_name,
                base_lookup=base_lookup,
                aoi_crs=aoi_crs,
            )

        footprint = image_geom_cache[
            image_name
        ]

        clipped = footprint.intersection(
            aoi_geom
        )

        if clipped.is_empty:
            continue

        if not clipped.is_valid:

            clipped = clipped.buffer(
                0
            )

        if (
            not clipped.is_empty
            and clipped.area > 0
        ):

            clipped_geometries.append(
                clipped
            )

    if not clipped_geometries:

        raise ValueError(
            f"{group.get('group_id')}: "
            "nenhuma geometria válida na AOI"
        )

    mosaic_union = unary_union(
        clipped_geometries
    )

    if not mosaic_union.is_valid:

        mosaic_union = mosaic_union.buffer(
            0
        )

    if mosaic_union.is_empty:

        raise ValueError(
            f"{group.get('group_id')}: "
            "união geométrica vazia"
        )

    mosaic_geom_cache[
        comp
    ] = mosaic_union

    return mosaic_union


# ============================================================
# VALIDAÇÃO DO A_j REAL JÁ EXISTENTE
# ============================================================

def validate_real_coverage(
    group: dict,
    mosaic_union,
    aoi_area: float,
) -> float:
    """
    Apenas valida.

    NÃO altera real_coverage_ratio.

    Confere se a geometria que usaremos para I_jk é a mesma
    que produziu o A_j real já salvo anteriormente.
    """

    group_id = group.get(
        "group_id",
        "?",
    )

    if "real_coverage_ratio" not in group:

        raise KeyError(
            f"{group_id}: "
            "real_coverage_ratio ausente"
        )

    saved_ratio = float(
        group[
            "real_coverage_ratio"
        ]
    )

    reconstructed_ratio = (
        float(
            mosaic_union.area
        )
        / float(
            aoi_area
        )
    )

    diff = abs(
        saved_ratio
        - reconstructed_ratio
    )

    if diff > REAL_COVERAGE_TOLERANCE:

        raise RuntimeError(
            f"{group_id}: A_j divergente | "
            f"salvo={saved_ratio:.15f} | "
            f"reconstruído="
            f"{reconstructed_ratio:.15f} | "
            f"diff={diff:.3e}"
        )

    return diff


# ============================================================
# TESTE BARATO DE BOUNDING BOX
# ============================================================

def bounds_disjoint(
    geom_a,
    geom_b,
) -> bool:
    """
    Retorna True quando os envelopes sequer se intersectam.

    Nesse caso:
        I_jk = 0

    sem necessidade de executar intersection().
    """

    minx1, miny1, maxx1, maxy1 = (
        geom_a.bounds
    )

    minx2, miny2, maxx2, maxy2 = (
        geom_b.bounds
    )

    return (
        maxx1 < minx2
        or maxx2 < minx1
        or maxy1 < miny2
        or maxy2 < miny1
    )


# ============================================================
# UMA INTERSEÇÃO GEOMÉTRICA
# ============================================================

def compute_pair_intersection(
    cache_key,
    geom_a,
    geom_b,
    aoi_area: float,
):
    """
    Executa uma única avaliação:

        I_jk = area(M_j ∩ M_k) / area(AOI)

    Função independente para permitir paralelização.
    """

    if bounds_disjoint(
        geom_a,
        geom_b,
    ):

        return (
            cache_key,
            0.0,
        )

    inter = geom_a.intersection(
        geom_b
    )

    if inter.is_empty:

        ratio = 0.0

    else:

        if not inter.is_valid:

            inter = inter.buffer(
                0
            )

        if inter.is_empty:

            inter_area = 0.0

        else:

            inter_area = float(
                inter.area
            )

        ratio = (
            inter_area
            / float(
                aoi_area
            )
        )

    # Proteção apenas contra resíduos numéricos.
    ratio = max(
        0.0,
        min(
            1.0,
            float(
                ratio
            ),
        ),
    )

    return (
        cache_key,
        ratio,
    )


# ============================================================
# TODOS OS I_{j,k} DO CENÁRIO
# ============================================================

def calculate_real_pair_overlaps(
    mosaic_groups: list[dict],
    group_geometries: dict[str, Any],
    aoi_area: float,
    pair_geometry_cache: dict[
        tuple[
            tuple[str, ...],
            tuple[str, ...],
        ],
        float,
    ],
    max_workers: int,
) -> dict[str, float]:
    """
    Calcula todos os:

        I_jk = area(M_j ∩ M_k) / area(AOI)

    para j < k.

    Otimizações:
    - cache entre cenários;
    - cache por composição, não por group_id;
    - elimina cálculos duplicados dentro do cenário;
    - bounding-box rejection;
    - operações GEOS novas em paralelo.
    """

    overlaps: dict[
        str,
        float,
    ] = {}

    pending_by_cache_key = {}

    # --------------------------------------------------------
    # Identificar pares novos e pares já em cache
    # --------------------------------------------------------

    for (
        group_a,
        group_b,
    ) in combinations(
        mosaic_groups,
        2,
    ):

        gid_a = group_a[
            "group_id"
        ]

        gid_b = group_b[
            "group_id"
        ]

        comp_a = composition_key(
            group_a
        )

        comp_b = composition_key(
            group_b
        )

        cache_key = (
            canonical_composition_pair(
                comp_a,
                comp_b,
            )
        )

        output_key = pair_key(
            gid_a,
            gid_b,
        )

        # Já foi calculado em cenário anterior.
        if cache_key in pair_geometry_cache:

            overlaps[
                output_key
            ] = pair_geometry_cache[
                cache_key
            ]

            continue

        # Mesmo par de composições pode aparecer mais de
        # uma vez com outros group_ids.
        if cache_key not in pending_by_cache_key:

            pending_by_cache_key[
                cache_key
            ] = {
                "geom_a": (
                    group_geometries[
                        gid_a
                    ]
                ),
                "geom_b": (
                    group_geometries[
                        gid_b
                    ]
                ),
                "output_keys": [
                    output_key
                ],
            }

        else:

            pending_by_cache_key[
                cache_key
            ][
                "output_keys"
            ].append(
                output_key
            )

    # --------------------------------------------------------
    # Tudo já estava em cache
    # --------------------------------------------------------

    if not pending_by_cache_key:

        expected_pairs = (
            len(
                mosaic_groups
            )
            * (
                len(
                    mosaic_groups
                )
                - 1
            )
            // 2
        )

        if (
            len(
                overlaps
            )
            != expected_pairs
        ):

            raise RuntimeError(
                "Número de I_jk inconsistente "
                "após cache: "
                f"esperado={expected_pairs}, "
                f"obtido={len(overlaps)}"
            )

        return overlaps

    total_new = len(
        pending_by_cache_key
    )

    logging.info(
        "    I_jk: %d pares geométricos novos | "
        "workers=%d | cache anterior=%d",
        total_new,
        max_workers,
        len(
            pair_geometry_cache
        ),
    )

    # --------------------------------------------------------
    # Paralelização
    # --------------------------------------------------------

    completed = 0

    started = time.perf_counter()

    with ThreadPoolExecutor(
        max_workers=max_workers
    ) as executor:

        futures = {}

        for (
            cache_key,
            item,
        ) in pending_by_cache_key.items():

            future = executor.submit(
                compute_pair_intersection,
                cache_key,
                item[
                    "geom_a"
                ],
                item[
                    "geom_b"
                ],
                aoi_area,
            )

            futures[
                future
            ] = cache_key

        for future in as_completed(
            futures
        ):

            (
                cache_key,
                ratio,
            ) = future.result()

            # O cache compartilhado é atualizado
            # pela thread principal.
            pair_geometry_cache[
                cache_key
            ] = ratio

            item = (
                pending_by_cache_key[
                    cache_key
                ]
            )

            for output_key in item[
                "output_keys"
            ]:

                overlaps[
                    output_key
                ] = ratio

            completed += 1

            if (
                completed % 25 == 0
                or completed == total_new
            ):

                elapsed = (
                    time.perf_counter()
                    - started
                )

                rate = (
                    completed / elapsed
                    if elapsed > 0
                    else 0.0
                )

                logging.info(
                    "    I_jk paralelo: "
                    "%d/%d | %.1f%% | "
                    "%.2f pares/s",
                    completed,
                    total_new,
                    (
                        100.0
                        * completed
                        / total_new
                    ),
                    rate,
                )

    # --------------------------------------------------------
    # Integridade
    # --------------------------------------------------------

    expected_pairs = (
        len(
            mosaic_groups
        )
        * (
            len(
                mosaic_groups
            )
            - 1
        )
        // 2
    )

    if (
        len(
            overlaps
        )
        != expected_pairs
    ):

        raise RuntimeError(
            "Quantidade de I_jk inconsistente: "
            f"esperado={expected_pairs}, "
            f"obtido={len(overlaps)}"
        )

    return overlaps


# ============================================================
# UM PRECALC
# ============================================================

def process_precalc(
    precalc_path: Path,
    area: str,
    base_lookup: dict[str, dict],
    aoi_crs,
    aoi_geom,
    image_geom_cache: dict[str, Any],
    mosaic_geom_cache: dict[
        tuple[str, ...],
        Any,
    ],
    pair_geometry_cache: dict[
        tuple[
            tuple[str, ...],
            tuple[str, ...],
        ],
        float,
    ],
    max_workers: int,
    dry_run: bool,
    backup: bool,
    force: bool,
) -> dict:

    started = time.perf_counter()

    data = load_json(
        precalc_path
    )

    groups = data.get(
        "mosaic_groups",
        [],
    )

    if not isinstance(
        groups,
        list,
    ):

        raise TypeError(
            "mosaic_groups inválido em "
            f"{precalc_path}"
        )

    if not groups:

        return {
            "area": area,
            "file": str(
                precalc_path
            ),
            "groups": 0,
            "pairs": 0,
            "max_real_coverage_diff": 0.0,
            "min_I_jk": None,
            "max_I_jk": None,
            "seconds": (
                time.perf_counter()
                - started
            ),
            "status": "NO_GROUPS",
            "error": "",
        }

    # --------------------------------------------------------
    # Arquivo já corrigido
    # --------------------------------------------------------

    existing_version = data.get(
        "mosaic_pair_overlap_version"
    )

    existing_lookup = data.get(
        "mosaic_pair_overlap_ratio"
    )

    if (
        existing_version
        == PAIR_METRICS_VERSION
        and isinstance(
            existing_lookup,
            dict,
        )
        and not force
    ):

        values = list(
            existing_lookup.values()
        )

        return {
            "area": area,
            "file": str(
                precalc_path
            ),
            "groups": len(
                groups
            ),
            "pairs": len(
                existing_lookup
            ),
            "max_real_coverage_diff": 0.0,
            "min_I_jk": (
                min(
                    values
                )
                if values
                else None
            ),
            "max_I_jk": (
                max(
                    values
                )
                if values
                else None
            ),
            "seconds": (
                time.perf_counter()
                - started
            ),
            "status": (
                "SKIPPED_ALREADY_OK"
            ),
            "error": "",
        }

    aoi_area = float(
        aoi_geom.area
    )

    group_geometries: dict[
        str,
        Any,
    ] = {}

    max_coverage_diff = 0.0

    # --------------------------------------------------------
    # Reconstruir M_j e validar A_j
    # --------------------------------------------------------

    for group in groups:

        gid = group.get(
            "group_id"
        )

        if not gid:

            raise ValueError(
                "Grupo sem group_id em "
                f"{precalc_path}"
            )

        mosaic_union = build_mosaic_union(
            group=group,
            base_lookup=base_lookup,
            aoi_crs=aoi_crs,
            aoi_geom=aoi_geom,
            image_geom_cache=(
                image_geom_cache
            ),
            mosaic_geom_cache=(
                mosaic_geom_cache
            ),
        )

        diff = validate_real_coverage(
            group=group,
            mosaic_union=mosaic_union,
            aoi_area=aoi_area,
        )

        max_coverage_diff = max(
            max_coverage_diff,
            diff,
        )

        group_geometries[
            gid
        ] = mosaic_union

    # --------------------------------------------------------
    # Calcular I_jk
    # --------------------------------------------------------

    overlaps = (
        calculate_real_pair_overlaps(
            mosaic_groups=groups,
            group_geometries=(
                group_geometries
            ),
            aoi_area=aoi_area,
            pair_geometry_cache=(
                pair_geometry_cache
            ),
            max_workers=(
                max_workers
            ),
        )
    )

    expected_pairs = (
        len(
            groups
        )
        * (
            len(
                groups
            )
            - 1
        )
        // 2
    )

    if (
        len(
            overlaps
        )
        != expected_pairs
    ):

        raise RuntimeError(
            f"{precalc_path}: "
            "quantidade de pares inválida | "
            f"esperado={expected_pairs} | "
            f"obtido={len(overlaps)}"
        )

    # --------------------------------------------------------
    # Acrescentar parâmetros corretos da instância
    # --------------------------------------------------------

    data[
        "mosaic_pair_overlap_ratio"
    ] = overlaps

    data[
        "mosaic_pair_overlap_version"
    ] = PAIR_METRICS_VERSION

    data[
        "mosaic_pair_overlap_definition"
    ] = (
        "I_jk = area(M_j intersection M_k) / area(AOI)"
    )

    # --------------------------------------------------------
    # Persistência
    # --------------------------------------------------------

    if not dry_run:

        if backup:

            backup_path = (
                precalc_path.with_suffix(
                    precalc_path.suffix
                    + ".bak_before_ijk"
                )
            )

            if not backup_path.exists():

                shutil.copy2(
                    precalc_path,
                    backup_path,
                )

        dump_json_atomic(
            precalc_path,
            data,
        )

    values = list(
        overlaps.values()
    )

    elapsed = (
        time.perf_counter()
        - started
    )

    return {
        "area": area,
        "file": str(
            precalc_path
        ),
        "groups": len(
            groups
        ),
        "pairs": len(
            overlaps
        ),
        "max_real_coverage_diff": (
            max_coverage_diff
        ),
        "min_I_jk": (
            min(
                values
            )
            if values
            else None
        ),
        "max_I_jk": (
            max(
                values
            )
            if values
            else None
        ),
        "seconds": elapsed,
        "status": (
            "DRY_RUN_OK"
            if dry_run
            else "UPDATED"
        ),
        "error": "",
    }


# ============================================================
# DESCOBERTA DOS PRECALCS
# ============================================================

def discover_precalcs(
    experiment_root: Path,
    area: str,
) -> list[Path]:
    """
    Localiza qualquer cenário já gerado dentro da execução:

    - baseline
    - central_threshold
    - deterministic
    - monte_carlo/cloud
    - monte_carlo/valid_pixels
    - etc.

    sem alterar sua organização.
    """

    pattern = (
        f"optimization_parameters-"
        f"{area}-precalc.json"
    )

    found = [
        path
        for path in (
            experiment_root.rglob(
                pattern
            )
        )
        if path.is_file()
    ]

    return sorted(
        found,
        key=lambda p: (
            str(
                p
            ).lower()
        ),
    )


# ============================================================
# RELATÓRIO
# ============================================================

def write_summary_csv(
    path: Path,
    rows: list[dict],
) -> None:

    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fields = [
        "area",
        "file",
        "groups",
        "pairs",
        "max_real_coverage_diff",
        "min_I_jk",
        "max_I_jk",
        "seconds",
        "status",
        "error",
    ]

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
# CLI
# ============================================================

def parse_args():

    default_cpu = (
        os.cpu_count()
        or 4
    )

    # Conservador no Windows/GEOS:
    # usa quase todos os threads, mas limita a 12 por padrão.
    default_workers = max(
        1,
        min(
            12,
            default_cpu - 1
            if default_cpu > 1
            else 1,
        ),
    )

    parser = argparse.ArgumentParser(
        description=(
            "Calcula I_jk geométrico real em todos os "
            "PRECALCs existentes da "
            "heuristic_sensitivity_v214."
        )
    )

    parser.add_argument(
        "--download-root",
        type=Path,
        default=DOWNLOAD_ROOT,
    )

    parser.add_argument(
        "--experiment-dir",
        default=EXPERIMENT_DIR,
    )

    parser.add_argument(
        "--areas",
        nargs="*",
        default=list(
            AREAS
        ),
        choices=AREAS,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=(
            "Número de threads para interseções "
            f"geométricas. Padrão atual: "
            f"{default_workers}."
        ),
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Calcula e valida, mas não altera "
            "nenhum JSON."
        ),
    )

    parser.add_argument(
        "--backup",
        action="store_true",
        help=(
            "Cria .bak_before_ijk antes de "
            "alterar cada PRECALC."
        ),
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Refaz arquivos que já contêm "
            "I_jk real."
        ),
    )

    args = parser.parse_args()

    if args.workers < 1:

        parser.error(
            "--workers deve ser >= 1"
        )

    return args


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    logging.info(
        "============================================================"
    )

    logging.info(
        "I_jk REAL ENTRE MOSAICOS"
    )

    logging.info(
        "============================================================"
    )

    logging.info(
        "Raiz: %s",
        args.download_root,
    )

    logging.info(
        "Experimento: %s",
        args.experiment_dir,
    )

    logging.info(
        "Áreas: %s",
        ", ".join(
            args.areas
        ),
    )

    logging.info(
        "CPU lógica detectada: %s",
        os.cpu_count(),
    )

    logging.info(
        "Workers: %d",
        args.workers,
    )

    logging.info(
        "Dry-run: %s",
        args.dry_run,
    )

    logging.info(
        "Backup: %s",
        args.backup,
    )

    logging.info(
        "Force: %s",
        args.force,
    )

    summary_rows: list[
        dict
    ] = []

    total_files = 0
    total_updated = 0
    total_skipped = 0
    total_errors = 0

    global_started = (
        time.perf_counter()
    )

    # ========================================================
    # ÁREAS
    # ========================================================

    for area in args.areas:

        area_started = (
            time.perf_counter()
        )

        logging.info(
            ""
        )

        logging.info(
            "============================================================"
        )

        logging.info(
            "ÁREA: %s",
            area,
        )

        logging.info(
            "============================================================"
        )

        experiment_root = (
            args.download_root
            / area
            / args.experiment_dir
        )

        if not experiment_root.is_dir():

            msg = (
                "Pasta do experimento "
                f"ausente: {experiment_root}"
            )

            logging.error(
                msg
            )

            summary_rows.append({
                "area": area,
                "file": "",
                "groups": "",
                "pairs": "",
                "max_real_coverage_diff": "",
                "min_I_jk": "",
                "max_I_jk": "",
                "seconds": "",
                "status": "AREA_ERROR",
                "error": msg,
            })

            total_errors += 1

            continue

        # ----------------------------------------------------
        # CATÁLOGO BASE
        # ----------------------------------------------------

        catalog_path = (
            experiment_root
            / "base"
            / "preprocessed_catalog.json"
        )

        if not catalog_path.is_file():

            msg = (
                "preprocessed_catalog.json "
                f"ausente: {catalog_path}"
            )

            logging.error(
                msg
            )

            summary_rows.append({
                "area": area,
                "file": "",
                "groups": "",
                "pairs": "",
                "max_real_coverage_diff": "",
                "min_I_jk": "",
                "max_I_jk": "",
                "seconds": "",
                "status": "AREA_ERROR",
                "error": msg,
            })

            total_errors += 1

            continue

        base_catalog = load_json(
            catalog_path
        )

        base_lookup = {
            item["filename"]: item
            for item in base_catalog
            if item.get(
                "filename"
            )
        }

        logging.info(
            "Catálogo base: %d imagens",
            len(
                base_lookup
            ),
        )

        # ----------------------------------------------------
        # AOI
        # ----------------------------------------------------

        try:

            aoi_path = resolve_aoi(
                area,
                experiment_root,
            )

            (
                aoi_gdf,
                aoi_geom,
            ) = load_aoi(
                aoi_path
            )

        except Exception as exc:

            msg = (
                f"{type(exc).__name__}: "
                f"{exc}"
            )

            logging.error(
                "%s: falha carregando AOI: %s",
                area,
                msg,
            )

            summary_rows.append({
                "area": area,
                "file": "",
                "groups": "",
                "pairs": "",
                "max_real_coverage_diff": "",
                "min_I_jk": "",
                "max_I_jk": "",
                "seconds": "",
                "status": "AREA_ERROR",
                "error": msg,
            })

            total_errors += 1

            continue

        logging.info(
            "AOI: %s",
            aoi_path,
        )

        logging.info(
            "CRS: %s",
            aoi_gdf.crs,
        )

        logging.info(
            "Área AOI: %.3f",
            aoi_geom.area,
        )

        # ----------------------------------------------------
        # PRECALCS
        # ----------------------------------------------------

        precalcs = discover_precalcs(
            experiment_root,
            area,
        )

        logging.info(
            "Precalcs encontrados: %d",
            len(
                precalcs
            ),
        )

        if not precalcs:

            logging.warning(
                "%s: nenhum PRECALC encontrado.",
                area,
            )

            continue

        # ----------------------------------------------------
        # CACHES COMPARTILHADOS NA ÁREA
        # ----------------------------------------------------

        # Uma imagem é reprojetada uma única vez.
        image_geom_cache: dict[
            str,
            Any,
        ] = {}

        # Uma composição de mosaico é unida uma única vez.
        mosaic_geom_cache: dict[
            tuple[str, ...],
            Any,
        ] = {}

        # Uma interseção entre duas composições é calculada
        # uma única vez, mesmo aparecendo em centenas de MCs.
        pair_geometry_cache: dict[
            tuple[
                tuple[str, ...],
                tuple[str, ...],
            ],
            float,
        ] = {}

        # ----------------------------------------------------
        # PROCESSAR ARQUIVOS
        # ----------------------------------------------------

        for (
            index,
            precalc_path,
        ) in enumerate(
            precalcs,
            start=1,
        ):

            total_files += 1

            logging.info(
                "[%d/%d] %s",
                index,
                len(
                    precalcs
                ),
                precalc_path,
            )

            try:

                row = process_precalc(
                    precalc_path=(
                        precalc_path
                    ),
                    area=area,
                    base_lookup=(
                        base_lookup
                    ),
                    aoi_crs=(
                        aoi_gdf.crs
                    ),
                    aoi_geom=(
                        aoi_geom
                    ),
                    image_geom_cache=(
                        image_geom_cache
                    ),
                    mosaic_geom_cache=(
                        mosaic_geom_cache
                    ),
                    pair_geometry_cache=(
                        pair_geometry_cache
                    ),
                    max_workers=(
                        args.workers
                    ),
                    dry_run=(
                        args.dry_run
                    ),
                    backup=(
                        args.backup
                    ),
                    force=(
                        args.force
                    ),
                )

                summary_rows.append(
                    row
                )

                if row[
                    "status"
                ] in (
                    "UPDATED",
                    "DRY_RUN_OK",
                ):

                    total_updated += 1

                elif row[
                    "status"
                ] == (
                    "SKIPPED_ALREADY_OK"
                ):

                    total_skipped += 1

                logging.info(
                    "  %s | "
                    "groups=%s | "
                    "pairs=%s | "
                    "max diff Aj=%.3e | "
                    "%.2fs",
                    row[
                        "status"
                    ],
                    row[
                        "groups"
                    ],
                    row[
                        "pairs"
                    ],
                    float(
                        row[
                            "max_real_coverage_diff"
                        ]
                        or 0.0
                    ),
                    float(
                        row[
                            "seconds"
                        ]
                        or 0.0
                    ),
                )

            except KeyboardInterrupt:

                logging.warning(
                    "Interrompido pelo usuário."
                )

                logging.warning(
                    "Arquivos já concluídos permanecem "
                    "salvos e serão pulados na retomada."
                )

                raise

            except Exception as exc:

                total_errors += 1

                error = (
                    f"{type(exc).__name__}: "
                    f"{exc}"
                )

                logging.exception(
                    "Erro processando %s",
                    precalc_path,
                )

                summary_rows.append({
                    "area": area,
                    "file": str(
                        precalc_path
                    ),
                    "groups": "",
                    "pairs": "",
                    "max_real_coverage_diff": "",
                    "min_I_jk": "",
                    "max_I_jk": "",
                    "seconds": "",
                    "status": "ERROR",
                    "error": error,
                })

        area_elapsed = (
            time.perf_counter()
            - area_started
        )

        logging.info(
            "%s caches: "
            "imagens=%d | "
            "mosaicos=%d | "
            "pares geométricos=%d",
            area,
            len(
                image_geom_cache
            ),
            len(
                mosaic_geom_cache
            ),
            len(
                pair_geometry_cache
            ),
        )

        logging.info(
            "%s concluída em %.2fs",
            area,
            area_elapsed,
        )

    # ========================================================
    # RELATÓRIO FINAL
    # ========================================================

    summary_path = (
        args.download_root
        / "mosaic_pair_overlap_repair_summary.csv"
    )

    write_summary_csv(
        summary_path,
        summary_rows,
    )

    total_elapsed = (
        time.perf_counter()
        - global_started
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
        "Arquivos encontrados/analisados: %d",
        total_files,
    )

    logging.info(
        "Processados/validados agora: %d",
        total_updated,
    )

    logging.info(
        "Já corrigidos e pulados: %d",
        total_skipped,
    )

    logging.info(
        "Erros: %d",
        total_errors,
    )

    logging.info(
        "Tempo total: %.2fs",
        total_elapsed,
    )

    logging.info(
        "Resumo: %s",
        summary_path,
    )

    if total_errors:

        logging.error(
            "A execução terminou com erros. "
            "Consulte o CSV de resumo."
        )

        raise SystemExit(
            2
        )


if __name__ == "__main__":
    main()