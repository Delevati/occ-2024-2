#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2.1.4-main-greedy-sensitivity.py

Adaptação experimental da Fase 1 a partir de:
- external_utils/2.1.1-main-greedy-plots.py
- external_utils/2.2-calc-area-2a2.py

Executa UMA área/estado por vez, sem interação:
1) pré-processa todos os mini-SAFE ZIPs uma única vez e preserva TODAS as
   imagens no catálogo pré-heurística (inclusive as rejeitadas no baseline);
2) cria cache das métricas de sobreposição usadas pela heurística;
3) executa baseline, Monte Carlo uniforme separado para cobertura de nuvens
   e proporção de pixels válidos, além da análise determinística do limiar
   de centralidade;
4) gera, por cenário:
   - all_processed_images_log.json
   - optimization_parameters.json
   - optimization_parameters-<AREA>-precalc.json  (pronto para a Fase 2/CPLEX)
   - scenario.json

Nos cenários de nuvens, o ruído é aplicado à estimativa agregada de
cloud_coverage e o mesmo delta do índice é propagado à cobertura de nuvem
na área de sobreposição. Nos cenários de pixels válidos, a perturbação é
aplicada a valid_pixels_percentage e effective_coverage é recalculada como
geographic_coverage * valid_pixels_percentage. O baseline preserva a lógica
operacional da 2.1.1.

BASE ESPACIAL 2.1.3 + SENSIBILIDADE 2.1.4
--------------
A cobertura geográfica NÃO mistura mais área projetada (m²) com área em
WGS84 (graus²). A AOI é sempre reprojetada para o CRS do raster antes do
cálculo. Se o CRS do raster for projetado, numerador e denominador são
calculados nesse mesmo CRS. Se for geográfico, ambos são transformados para
EPSG:6933 (equal-area) apenas para o cálculo de área.

A versão também consegue reparar um preprocessed_catalog.json da 2.1.2 com
--reuse-base, usando bounds + CRS já persistidos, sem reler os rasters.
Cenários antigos sem a marca spatial_metrics_version são recalculados
automaticamente.

Uso:
  python 2.1.4-main-greedy-sensitivity.py --state RS

Teste:
  python 2.1.4-main-greedy-sensitivity.py --state RS --max-products 10 --mc-reps 2

Somente preparação do catálogo/cache:
  python 2.1.4-main-greedy-sensitivity.py --state RS --prepare-only
"""
from __future__ import annotations

import argparse
import csv
import copy
import hashlib
import itertools
import json
import logging
import math
import re
import shutil
import sys
import tempfile
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pyproj
import rasterio
from rasterio.mask import geometry_mask
from shapely.geometry import Polygon, box, mapping
from shapely.ops import transform as shapely_transform, unary_union



# Localiza code/greedy_utils.
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent.parent / "external_utils"))
from ijk_verification import process_precalc
for candidate in (
    HERE.parent,
    HERE.parent / "code",
    HERE.parent.parent,
    HERE.parent.parent / "code",
):
    if (candidate / "greedy_utils").is_dir():
        sys.path.insert(0, str(candidate))
        break

try:
    from greedy_utils.image_processing import calculate_cloud_coverage
    from greedy_utils.metadata_utils import get_date_from_xml, extract_orbit_from_filename, get_cloud_cover_in_geom
except Exception as exc:
    raise RuntimeError(
        "greedy_utils não foi encontrado. Coloque este script em "
        r"E:\5.coverage_otimization\occ-2024-2\code "
        "ou ajuste o PYTHONPATH."
    ) from exc

# Constantes congeladas da configuration.py usada pela 2.1.1.
MOSAIC_MIN_CONTRIBUTION_THRESHOLD = 0.05
MOSAIC_TARGET_COVERAGE = 0.85
CENTRAL_IMAGE_EFFECTIVE_COVERAGE_THRESHOLD = 0.30
COMPLEMENT_IMAGE_MIN_GEOGRAPHIC_COVERAGE_THRESHOLD = 0.02
MOSAIC_TIME_WINDOW_DAYS = 5
MAX_CLOUD_COVERAGE_THRESHOLD = 0.40
OVERLAP_QUALITY_WEIGHT = 0.30

DEFAULT_DOWNLOAD_ROOT = Path(r"F:\Downloads")
DEFAULT_AOI_ROOT = Path(r"E:\5.coverage_otimization\occ-2024-2\code\APA-input\recapture")
AOIS = {
    "AL": (DEFAULT_AOI_ROOT / "AL" / "multi-polygon-reproj.shp",),
    "BA": (DEFAULT_AOI_ROOT / "BA" / "ucs_bahia_31984.shp",),
    "MT": (
        DEFAULT_AOI_ROOT / "MT" / "ucs_pantanal_mt_31981.shp",
        DEFAULT_AOI_ROOT / "MT" / "ucs_pantanal_mg_31981.shp",
        DEFAULT_AOI_ROOT / "MG" / "ucs_pantanal_mg_31981.shp",  # legado
    ),
    "MG-SP-RJ": (DEFAULT_AOI_ROOT / "MG-SP-RJ" / "APA_Mantiqueira_mgrjsp_31983.shp",),
    "PI-PE-CE": (DEFAULT_AOI_ROOT / "PI-PE-CE" / "ucs_pe-pi-ce_31984.shp",),
    "RS": (DEFAULT_AOI_ROOT / "RS" / "ibirapuita_31982.shp",),
}
DEFAULT_DET_PP = [1.0, 2.5, 5.0, 10.0]
DEFAULT_MC_PP = [1.0, 2.5, 5.0, 10.0]
DEFAULT_CENTRAL_THRESHOLDS_PP = [20.0, 30.0, 40.0]
EXPERIMENT_VERSION = "2.1.4-sensitivity-v2-85target"

SPATIAL_METRICS_VERSION = "2.1.3-crs-safe-area-v1"
EQUAL_AREA_CRS = "EPSG:6933"

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


class Encoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, rasterio.coords.BoundingBox):
            return dict(left=obj.left, bottom=obj.bottom, right=obj.right, top=obj.top)
        return super().default(obj)


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, cls=Encoder)
    tmp.replace(path)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clip01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def dt(v: Any) -> datetime | None:
    if isinstance(v, datetime):
        return v
    if isinstance(v, str) and v:
        try:
            return datetime.fromisoformat(v)
        except ValueError:
            return None
    return None


def token(v: float) -> str:
    if float(v).is_integer():
        return f"{int(v):02d}"
    a, b = f"{v:g}".split(".", 1)
    return f"{int(a):02d}p{b}"


def pair_key(a: str, b: str) -> str:
    return "||".join(sorted((a, b)))


def resolve_aoi(state: str, override: str | None) -> Path:
    if override:
        p = Path(override)
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    state = state.upper()
    if state not in AOIS:
        raise KeyError(f"Área desconhecida: {state}")
    existing = [p for p in AOIS[state] if p.is_file()]
    if not existing:
        raise FileNotFoundError("AOI não encontrada. Testado:\n" + "\n".join(map(str, AOIS[state])))
    if len(existing) > 1:
        logging.warning("Mais de uma AOI candidata para %s; usando %s", state, existing[0])
    return existing[0]


def load_aoi(path: Path):
    original = gpd.read_file(path)
    if original.empty or original.crs is None:
        raise ValueError(f"AOI vazia ou sem CRS: {path}")
    wgs = original.to_crs("EPSG:4326")
    uw = wgs.union_all() if hasattr(wgs, "union_all") else wgs.unary_union
    if not uw.is_valid:
        uw = uw.buffer(0)
    wgs_union = gpd.GeoDataFrame(geometry=[uw], crs="EPSG:4326")
    uo = original.union_all() if hasattr(original, "union_all") else original.unary_union
    if not uo.is_valid:
        uo = uo.buffer(0)
    return original, wgs_union, uo


def suitability(geo: float, valid: float, eff: float, cloud: float):
    if valid <= 1e-6:
        return False, f"IMAGEM SEM PIXELS VÁLIDOS NA AOI ({valid:.2%})"
    if geo < COMPLEMENT_IMAGE_MIN_GEOGRAPHIC_COVERAGE_THRESHOLD:
        return False, f"IMAGEM COM COBERTURA GEOGRÁFICA INSUFICIENTE ({geo:.2%} < {COMPLEMENT_IMAGE_MIN_GEOGRAPHIC_COVERAGE_THRESHOLD:.0%})"
    min_eff = COMPLEMENT_IMAGE_MIN_GEOGRAPHIC_COVERAGE_THRESHOLD * 0.5
    if eff < min_eff:
        return False, f"IMAGEM COM COBERTURA EFETIVA INSUFICIENTE ({eff:.2%} < {min_eff:.0%})"
    if cloud > MAX_CLOUD_COVERAGE_THRESHOLD:
        return False, f"IMAGEM REJEITADA: Muitas nuvens ({cloud:.1%} > {MAX_CLOUD_COVERAGE_THRESHOLD:.0%})"
    return True, "OK"


def classify(eff: float, central_threshold: float = CENTRAL_IMAGE_EFFECTIVE_COVERAGE_THRESHOLD) -> str:
    return "central" if eff >= central_threshold else "complement"

def find_member(names: list[str], suffix: str) -> str:
    m = [x for x in names if x.endswith(suffix)]
    if not m:
        raise FileNotFoundError(f"*{suffix} ausente")
    if len(m) > 1:
        raise RuntimeError(f"{len(m)} arquivos *{suffix}; granule ambíguo")
    return m[0]


def extract_three(zip_path: Path, tmp: Path):
    with zipfile.ZipFile(zip_path, "r") as z:
        bad = z.testzip()
        if bad:
            raise zipfile.BadZipFile(f"CRC inválido: {bad}")
        names = z.namelist()
        members = {
            "xml": find_member(names, "MTD_MSIL2A.xml"),
            "mask": find_member(names, "MSK_CLDPRB_20m.jp2"),
            "tci": find_member(names, "TCI_10m.jp2"),
        }
        out = {}
        for k, member in members.items():
            dst = tmp / Path(member).name
            with z.open(member) as src, dst.open("wb") as target:
                shutil.copyfileobj(src, target)
            out[k] = dst
        return out


def serial_bounds(b):
    if b is None:
        return None
    if isinstance(b, dict):
        return {k: float(b[k]) for k in ("left", "bottom", "right", "top")}
    return dict(left=float(b.left), bottom=float(b.bottom), right=float(b.right), top=float(b.top))



def _union_geometry(gdf: gpd.GeoDataFrame):
    """Retorna uma única geometria válida a partir da AOI."""
    if gdf.empty:
        raise ValueError("AOI vazia")
    geom = gdf.union_all() if hasattr(gdf, "union_all") else gdf.unary_union
    if geom is None or geom.is_empty:
        raise ValueError("AOI sem geometria utilizável")
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.is_empty or not geom.is_valid:
        raise ValueError("AOI inválida após tentativa de correção geométrica")
    return geom


def _area_ratio_same_units(aoi_geom, image_geom, crs) -> tuple[float, float, float, str]:
    """
    Calcula coverage = area(AOI ∩ footprint) / area(AOI) garantindo
    que numerador e denominador estejam na MESMA unidade.

    Retorna:
        coverage, intersection_area, aoi_area, area_crs
    """
    crs_obj = pyproj.CRS.from_user_input(crs)

    if crs_obj.is_projected:
        aoi_area_geom = aoi_geom
        image_area_geom = image_geom
        area_crs = crs_obj.to_string()
    else:
        # Raster em CRS geográfico: reprojeta AMBAS as geometrias para
        # uma projeção equal-area antes de medir área.
        transformer = pyproj.Transformer.from_crs(
            crs_obj,
            EQUAL_AREA_CRS,
            always_xy=True,
        ).transform
        aoi_area_geom = shapely_transform(transformer, aoi_geom)
        image_area_geom = shapely_transform(transformer, image_geom)
        area_crs = EQUAL_AREA_CRS

    aoi_area = float(aoi_area_geom.area)
    if not math.isfinite(aoi_area) or aoi_area <= 0:
        raise ValueError(
            f"Área da AOI inválida ({aoi_area}) no CRS de área {area_crs}"
        )

    intersection = aoi_area_geom.intersection(image_area_geom)
    intersection_area = (
        float(intersection.area)
        if intersection is not None and not intersection.is_empty
        else 0.0
    )

    raw_coverage = intersection_area / aoi_area
    if not math.isfinite(raw_coverage):
        raise ValueError(
            f"Cobertura geográfica não finita: {raw_coverage}"
        )

    # Tolerância apenas contra ruído numérico; valores materialmente fora
    # de [0, 1] indicam erro geométrico e não são silenciados.
    if raw_coverage < -1e-9 or raw_coverage > 1.0 + 1e-9:
        raise ValueError(
            "Cobertura geográfica fora de [0,1]: "
            f"{raw_coverage:.12f}"
        )

    coverage = min(1.0, max(0.0, raw_coverage))
    return coverage, intersection_area, aoi_area, area_crs


def calculate_coverage_metrics_crs_safe(
    raster_path: Path,
    aoi_wgs: gpd.GeoDataFrame,
) -> dict[str, Any]:
    """
    Calcula geographic_coverage, valid_pixels_percentage e effective_coverage.

    A AOI pode chegar em qualquer CRS suportado pelo GeoPandas. Ela é
    reprojetada automaticamente para o CRS do raster. O cálculo de área
    nunca mistura CRS/unidades.
    """
    metrics = {
        "geographic_coverage": 0.0,
        "valid_pixels_percentage": 0.0,
        "effective_coverage": 0.0,
        "bounds": None,
        "crs": None,
        "area_crs": None,
        "aoi_area_for_coverage": None,
        "intersection_area_for_coverage": None,
        "spatial_metrics_version": SPATIAL_METRICS_VERSION,
    }

    with rasterio.open(raster_path) as src:
        if src.crs is None:
            raise ValueError(f"Raster sem CRS: {raster_path}")

        metrics["bounds"] = src.bounds
        metrics["crs"] = src.crs

        aoi_raster = aoi_wgs.to_crs(src.crs)
        aoi_geom = _union_geometry(aoi_raster)
        image_geom = box(*src.bounds)

        (
            geographic_coverage,
            intersection_area,
            aoi_area,
            area_crs,
        ) = _area_ratio_same_units(
            aoi_geom,
            image_geom,
            src.crs,
        )

        metrics["geographic_coverage"] = geographic_coverage
        metrics["area_crs"] = area_crs
        metrics["aoi_area_for_coverage"] = aoi_area
        metrics["intersection_area_for_coverage"] = intersection_area

        # Pixel válido continua sendo medido somente dentro da AOI
        # rasterizada no grid da própria imagem.
        aoi_mask = geometry_mask(
            [mapping(aoi_geom)],
            out_shape=(src.height, src.width),
            transform=src.transform,
            invert=True,
        )

        raster_data = src.read(1, masked=False)
        raster_data_aoi = raster_data[aoi_mask]

        total_pixels_in_aoi = int(raster_data_aoi.size)
        valid_pixels_in_aoi = int(np.sum(raster_data_aoi > 0))

        valid_percentage = (
            valid_pixels_in_aoi / total_pixels_in_aoi
            if total_pixels_in_aoi > 0
            else 0.0
        )
        if valid_percentage < -1e-12 or valid_percentage > 1.0 + 1e-12:
            raise ValueError(
                "valid_pixels_percentage fora de [0,1]: "
                f"{valid_percentage}"
            )

        metrics["valid_pixels_percentage"] = min(
            1.0,
            max(0.0, float(valid_percentage)),
        )
        metrics["effective_coverage"] = (
            metrics["geographic_coverage"]
            * metrics["valid_pixels_percentage"]
        )

    return metrics


def recalculate_spatial_metrics_from_bounds(
    item: dict[str, Any],
    aoi_wgs: gpd.GeoDataFrame,
) -> dict[str, Any]:
    """
    Repara uma entrada pré-processada antiga usando bounds + CRS já salvos.

    Não precisa reabrir TCI. valid_pixels_percentage continua sendo o valor
    já medido no raster; geographic_coverage e effective_coverage são
    recalculados corretamente.
    """
    repaired = copy.deepcopy(item)

    if repaired.get("preprocess_status") != "ok":
        repaired["spatial_metrics_version"] = SPATIAL_METRICS_VERSION
        return repaired

    bounds = repaired.get("bounds")
    crs = repaired.get("crs")

    if not isinstance(bounds, dict) or not crs:
        raise ValueError(
            f"{repaired.get('filename')}: bounds/CRS ausentes; "
            "não é possível reparar a cobertura sem reler o raster."
        )

    aoi_raster = aoi_wgs.to_crs(crs)
    aoi_geom = _union_geometry(aoi_raster)
    image_geom = box(
        float(bounds["left"]),
        float(bounds["bottom"]),
        float(bounds["right"]),
        float(bounds["top"]),
    )

    (
        geographic_coverage,
        intersection_area,
        aoi_area,
        area_crs,
    ) = _area_ratio_same_units(
        aoi_geom,
        image_geom,
        crs,
    )

    valid = float(
        repaired.get("valid_pixels_percentage", 0.0)
    )
    if valid < -1e-12 or valid > 1.0 + 1e-12:
        raise ValueError(
            f"{repaired.get('filename')}: "
            f"valid_pixels_percentage inválido: {valid}"
        )
    valid = min(1.0, max(0.0, valid))

    repaired["geographic_coverage"] = geographic_coverage
    repaired["valid_pixels_percentage"] = valid
    repaired["effective_coverage"] = geographic_coverage * valid
    repaired["area_crs"] = area_crs
    repaired["aoi_area_for_coverage"] = aoi_area
    repaired["intersection_area_for_coverage"] = intersection_area
    repaired["spatial_metrics_version"] = SPATIAL_METRICS_VERSION
    repaired["spatial_metrics_repaired_from_bounds"] = True

    return repaired


def normalize_catalog_spatial_metrics(
    catalog: list[dict[str, Any]],
    aoi_wgs: gpd.GeoDataFrame,
) -> tuple[list[dict[str, Any]], int]:
    """
    Garante que todo catálogo reutilizado esteja na versão espacial atual.
    Entradas antigas são reparadas deterministicamente.
    """
    normalized: list[dict[str, Any]] = []
    repaired_count = 0

    for item in catalog:
        if item.get("spatial_metrics_version") == SPATIAL_METRICS_VERSION:
            normalized.append(item)
            continue

        normalized.append(
            recalculate_spatial_metrics_from_bounds(
                item,
                aoi_wgs,
            )
        )
        repaired_count += 1

    return normalized, repaired_count

def preprocess_zip(
    zip_path: Path,
    aoi_wgs: gpd.GeoDataFrame,
    mask_cache: Path,
):
    r = dict(
        filename=zip_path.name,
        source_zip=str(zip_path),
        preprocess_status="error",
        preprocess_reason="unknown",
        date=None,
        orbit=None,
        geographic_coverage=0.0,
        valid_pixels_percentage=0.0,
        effective_coverage=0.0,
        baseline_cloud_coverage=1.0,
        bounds=None,
        crs=None,
        area_crs=None,
        aoi_area_for_coverage=None,
        intersection_area_for_coverage=None,
        spatial_metrics_version=SPATIAL_METRICS_VERSION,
        cloud_mask_path=None,
    )

    with tempfile.TemporaryDirectory(prefix="greedy_pre_") as td:
        try:
            p = extract_three(zip_path, Path(td))

            date_obj = get_date_from_xml(p["xml"])
            orbit = extract_orbit_from_filename(zip_path.name)
            r["date"] = date_obj.isoformat() if date_obj else None
            r["orbit"] = orbit

            if not date_obj:
                r["preprocess_reason"] = "Date extraction failed"
                return r

            # CORREÇÃO: a função recebe a AOI e resolve o CRS internamente.
            metrics = calculate_coverage_metrics_crs_safe(
                p["tci"],
                aoi_wgs,
            )

            with rasterio.open(p["mask"]) as src:
                mask_crs = src.crs

            if not mask_crs:
                r["preprocess_reason"] = "Mask sem CRS"
                return r

            aoi_mask = aoi_wgs.to_crs(mask_crs)
            cloud = calculate_cloud_coverage(
                p["mask"],
                aoi_mask,
            )

            mdir = (
                mask_cache
                / re.sub(
                    r"[^A-Za-z0-9._-]+",
                    "_",
                    zip_path.stem,
                )
            )
            mdir.mkdir(parents=True, exist_ok=True)
            final_mask = mdir / p["mask"].name
            shutil.copy2(p["mask"], final_mask)

            r.update(
                preprocess_status="ok",
                preprocess_reason="OK",
                geographic_coverage=float(
                    metrics["geographic_coverage"]
                ),
                valid_pixels_percentage=float(
                    metrics["valid_pixels_percentage"]
                ),
                effective_coverage=float(
                    metrics["effective_coverage"]
                ),
                baseline_cloud_coverage=float(cloud),
                bounds=serial_bounds(metrics["bounds"]),
                crs=(
                    str(metrics["crs"])
                    if metrics["crs"]
                    else None
                ),
                area_crs=metrics["area_crs"],
                aoi_area_for_coverage=float(
                    metrics["aoi_area_for_coverage"]
                ),
                intersection_area_for_coverage=float(
                    metrics["intersection_area_for_coverage"]
                ),
                spatial_metrics_version=SPATIAL_METRICS_VERSION,
                cloud_mask_path=str(final_mask.resolve()),
            )
            return r

        except Exception as e:
            r["preprocess_reason"] = (
                f"{type(e).__name__}: {e}"
            )
            return r

def build_catalog(
    zip_dir: Path,
    aoi_wgs: gpd.GeoDataFrame,
    base_dir: Path,
    max_products: int,
):
    mask_cache = base_dir / "mask_cache"
    mask_cache.mkdir(parents=True, exist_ok=True)

    zips = sorted(zip_dir.glob("S2*.zip"))
    if max_products > 0:
        zips = zips[:max_products]

    if not zips:
        raise FileNotFoundError(
            f"Nenhum S2*.zip em {zip_dir}"
        )

    out = []
    for i, zp in enumerate(zips, 1):
        logging.info(
            "[PRE %d/%d] %s",
            i,
            len(zips),
            zp.name,
        )
        item = preprocess_zip(
            zp,
            aoi_wgs,
            mask_cache,
        )
        out.append(item)
        logging.info(
            "  %s | %s | geo=%.6f valid=%.6f eff=%.6f",
            item["preprocess_status"],
            item["preprocess_reason"],
            float(item.get("geographic_coverage", 0.0)),
            float(item.get("valid_pixels_percentage", 0.0)),
            float(item.get("effective_coverage", 0.0)),
        )

    return out

def bounds_wgs(item):
    b, crs = item.get("bounds"), item.get("crs")
    if not isinstance(b, dict) or not crs:
        return None
    try:
        poly = box(b["left"], b["bottom"], b["right"], b["top"])
        tr = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform
        poly = shapely_transform(tr, poly)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly if poly.is_valid else None
    except Exception:
        return None


def build_overlap_cache(catalog, max_days: int):
    valid = [x for x in catalog if x.get("preprocess_status") == "ok" and dt(x.get("date"))]
    polys = {x["filename"]: bounds_wgs(x) for x in valid}
    pairs = {}
    for i, a in enumerate(valid):
        da = dt(a["date"])
        for b in valid[i+1:]:
            db = dt(b["date"])
            days = abs((da - db).days)
            if days > max_days:
                continue
            na, nb = a["filename"], b["filename"]
            entry = dict(
                a=na, b=nb, days_diff=days,
                overlap_exists=False,
                overlap_geometry_wgs84=None,
                cloud_a_in_overlap=None,
                cloud_b_in_overlap=None,
            )
            pa, pb = polys.get(na), polys.get(nb)
            if pa is not None and pb is not None:
                try:
                    ov = pa.intersection(pb) if pa.intersects(pb) else None
                    # Mantém a 2.1.1: apenas Polygon é considerado.
                    if ov is not None and not ov.is_empty and ov.is_valid and isinstance(ov, Polygon):
                        entry.update(
                            overlap_exists=True,
                            overlap_geometry_wgs84=mapping(ov),
                            cloud_a_in_overlap=float(get_cloud_cover_in_geom(a["cloud_mask_path"], ov)),
                            cloud_b_in_overlap=float(get_cloud_cover_in_geom(b["cloud_mask_path"], ov)),
                        )
                except Exception as e:
                    entry["overlap_error"] = f"{type(e).__name__}: {e}"
            pairs[pair_key(na, nb)] = entry
    return {"max_days": max_days, "pair_count": len(pairs), "pairs": pairs}


def ordered_pair_cloud(pair, base_name, other_name):
    if pair["a"] == base_name and pair["b"] == other_name:
        return pair.get("cloud_a_in_overlap"), pair.get("cloud_b_in_overlap")
    if pair["b"] == base_name and pair["a"] == other_name:
        return pair.get("cloud_b_in_overlap"), pair.get("cloud_a_in_overlap")
    return None, None


def compatibility(base, other, max_days, cache):
    bd, od = dt(base.get("date")), dt(other.get("date"))
    if not bd or not od:
        return None
    days = abs((bd - od).days)
    if days > max_days:
        return None
    pair = cache.get("pairs", {}).get(pair_key(base["filename"], other["filename"]))
    if pair is None:
        return None

    orbit_match = base.get("orbit") is not None and base.get("orbit") == other.get("orbit")
    orbit_bonus = 0.05 if orbit_match else 0.0
    better = None

    if pair.get("overlap_exists"):
        cb0, co0 = ordered_pair_cloud(pair, base["filename"], other["filename"])
        if cb0 is None or co0 is None:
            return None
        cb = clip01(cb0 + float(base.get("cloud_delta", 0.0)))
        co = clip01(co0 + float(other.get("cloud_delta", 0.0)))
        better = base if cb <= co else other
        overlap_details = {
            "overlap_geometry_wgs84": pair.get("overlap_geometry_wgs84"),
            "cloud_cover_base_in_overlap": cb,
            "cloud_cover_other_in_overlap": co,
            "prioritized_image_filename": better["filename"],
        }
    else:
        cb = co = 1.0
        overlap_details = {"overlap_exists": False}

    qb = (1.0 - base.get("cloud_coverage", 1.0)) * base.get("valid_pixels_percentage", 0.0)
    qo = (1.0 - other.get("cloud_coverage", 1.0)) * other.get("valid_pixels_percentage", 0.0)
    if better:
        qov = (1.0 - min(cb, co)) * better.get("valid_pixels_percentage", 0.0)
    else:
        qov = (qb + qo) / 2.0
    refined = (1.0 - OVERLAP_QUALITY_WEIGHT) * ((qb + qo) / 2.0) + OVERLAP_QUALITY_WEIGHT * qov

    uncovered = max(0.0, 1.0 - base.get("geographic_coverage", 0.0))
    overlap_factor = 0.4 if other.get("class") == "central" else 0.2
    added = min(uncovered, other.get("geographic_coverage", 0.0) * (1.0 - overlap_factor))
    new_cov = min(1.0, base.get("geographic_coverage", 0.0) + added)
    return {
        "image": other,
        "days_diff": days,
        "estimated_coverage_after_add": new_cov,
        "refined_quality_factor": refined,
        "effectiveness_score": added * refined + orbit_bonus,
        "orbit_match": orbit_match,
        "overlap_details": overlap_details,
    }


def find_mosaics(metadata, cache):
    """
    Gera mosaicos candidatos preservando a lógica de compatibilidade da 2.1.2,
    mas aplicando explicitamente:
      - meta de cobertura do mosaico = 85%;
      - contribuição mínima por adição = 5%;
      - janela temporal fixa = 5 dias;
      - compatibilidade temporal entre o novo índice e todos os já selecionados.

    A meta de 85% é critério de parada da construção, não o limiar de
    centralidade. O limiar de centralidade continua sendo tratado separadamente.
    """
    mosaics = []
    centrals = metadata.get("central", [])
    complements = metadata.get("complement", [])
    if not centrals and not complements:
        return []

    processed_centrals = set()

    for central in centrals:
        if central["filename"] in processed_centrals:
            continue

        compatible = []

        for comp in complements:
            x = compatibility(
                central,
                comp,
                MOSAIC_TIME_WINDOW_DAYS,
                cache,
            )
            if x:
                compatible.append(x)

        for other in centrals:
            if other["filename"] == central["filename"]:
                continue
            x = compatibility(
                central,
                other,
                MOSAIC_TIME_WINDOW_DAYS,
                cache,
            )
            if x:
                compatible.append(x)

        compatible.sort(
            key=lambda x: x["effectiveness_score"],
            reverse=True,
        )

        components = [central]
        selected_details = []
        coverage = float(
            central.get("geographic_coverage", 0.0)
        )
        central_geo = coverage

        for candidate in compatible:
            if coverage >= MOSAIC_TARGET_COVERAGE:
                break

            other = candidate["image"]
            other_date = other.get("date")
            if not isinstance(other_date, datetime):
                continue

            # O pseudocódigo exige compatibilidade temporal com todos
            # os índices já incorporados ao mosaico.
            temporal_ok = True
            for selected in components:
                selected_date = selected.get("date")
                if (
                    not isinstance(selected_date, datetime)
                    or abs((other_date - selected_date).days)
                    > MOSAIC_TIME_WINDOW_DAYS
                ):
                    temporal_ok = False
                    break
            if not temporal_ok:
                continue

            # Reutiliza exatamente a estimativa incremental já calculada
            # pela compatibilidade da implementação corrente.
            pair_after = float(
                candidate.get(
                    "estimated_coverage_after_add",
                    central_geo,
                )
            )
            contribution = max(
                0.0,
                pair_after - central_geo,
            )

            # Texto/metodologia: pelo menos 5% de cobertura adicional.
            if (
                contribution + 1e-12
                < MOSAIC_MIN_CONTRIBUTION_THRESHOLD
            ):
                continue

            new_coverage = min(
                1.0,
                coverage + contribution,
            )
            if new_coverage <= coverage + 1e-12:
                continue

            components.append(other)
            selected_details.append(candidate)
            coverage = new_coverage

        # Mantém o comportamento de gerar grupo quando houve composição.
        # Uma central isolada só é emitida se já satisfizer a meta de 85%.
        if (
            len(components) == 1
            and coverage < MOSAIC_TARGET_COVERAGE
        ):
            continue

        dates = [
            x["date"]
            for x in components
            if isinstance(x.get("date"), datetime)
        ]
        if not dates:
            continue

        quality = sum(
            (1.0 - x["cloud_coverage"])
            * x["valid_pixels_percentage"]
            for x in components
        ) / len(components)

        overlap_details = []
        for x in selected_details:
            if x.get("overlap_details"):
                overlap_details.append({
                    "base_image": central["filename"],
                    "other_image": x["image"]["filename"],
                    **x["overlap_details"],
                })

        mosaics.append({
            "type": "mixed_mosaic",
            "base_image": central["filename"],
            "component_images": [
                x["filename"] for x in components
            ],
            "estimated_coverage": coverage,
            "target_coverage": MOSAIC_TARGET_COVERAGE,
            "target_reached": (
                coverage >= MOSAIC_TARGET_COVERAGE
            ),
            "avg_quality_factor": quality,
            "time_window_start": min(dates).isoformat(),
            "time_window_end": max(dates).isoformat(),
            "component_details": [
                {
                    "filename": x["filename"],
                    "class": x["class"],
                    "date": (
                        x["date"].isoformat()
                        if isinstance(x.get("date"), datetime)
                        else None
                    ),
                }
                for x in components
            ],
            "contains_sar": True,
            "overlap_details": overlap_details,
        })

        for x in components:
            if x["class"] == "central":
                processed_centrals.add(x["filename"])

    # Ramo legado de grupos somente complementares.
    # Mantido nesta versão para não eliminar comportamento histórico sem
    # uma decisão metodológica separada. A parada também passa a usar 85%.
    groups = defaultdict(list)
    for comp in complements:
        d = comp.get("date")
        if isinstance(d, datetime):
            groups[
                f"{d.strftime('%Y-%m-%d')}_R"
                f"{comp.get('orbit', 'unknown')}"
            ].append(comp)

    for images in groups.values():
        if len(images) < 2:
            continue

        images.sort(
            key=lambda x: x.get(
                "geographic_coverage",
                0.0,
            ),
            reverse=True,
        )
        selected = [images[0]]
        coverage = float(
            images[0].get(
                "geographic_coverage",
                0.0,
            )
        )
        qsum = (
            (1.0 - images[0].get("cloud_coverage", 1.0))
            * images[0].get(
                "valid_pixels_percentage",
                0.0,
            )
        )

        for img in images[1:]:
            if coverage >= MOSAIC_TARGET_COVERAGE:
                break

            contribution = (
                float(
                    img.get(
                        "geographic_coverage",
                        0.0,
                    )
                )
                * 0.6
            )
            if (
                contribution + 1e-12
                < MOSAIC_MIN_CONTRIBUTION_THRESHOLD
            ):
                continue

            potential = min(
                1.0,
                coverage + contribution,
            )
            if potential <= coverage + 1e-12:
                continue

            coverage = potential
            selected.append(img)
            qsum += (
                (1.0 - img.get("cloud_coverage", 1.0))
                * img.get(
                    "valid_pixels_percentage",
                    0.0,
                )
            )

        # 50% é mantido somente como regra histórica de aceitação desse
        # ramo legado; 85% é a meta de construção/parada.
        if coverage > 0.5 and len(selected) >= 2:
            dates = [x["date"] for x in selected]
            mosaics.append({
                "type": "complement_only",
                "component_images": [
                    x["filename"] for x in selected
                ],
                "estimated_coverage": coverage,
                "target_coverage": MOSAIC_TARGET_COVERAGE,
                "target_reached": (
                    coverage >= MOSAIC_TARGET_COVERAGE
                ),
                "avg_quality_factor": (
                    qsum / len(selected)
                ),
                "time_window_start": min(dates).isoformat(),
                "time_window_end": max(dates).isoformat(),
                "component_details": [
                    {
                        "filename": x["filename"],
                        "class": x["class"],
                        "date": x["date"].isoformat(),
                    }
                    for x in selected
                ],
                "contains_sar": True,
                "overlap_details": [],
            })

    mosaics.sort(
        key=lambda x: (
            x.get("estimated_coverage", 0.0),
            x.get("avg_quality_factor", 0.0),
        ),
        reverse=True,
    )
    return mosaics

def scenario_metadata(base_catalog, sc):
    all_items, md = [], {"central": [], "complement": []}
    cloud_deltas = sc.get("cloud_deltas", {})
    valid_deltas = sc.get("valid_deltas", {})
    central_threshold = float(
        sc.get("central_threshold", CENTRAL_IMAGE_EFFECTIVE_COVERAGE_THRESHOLD)
    )

    for base in base_catalog:
        item = copy.deepcopy(base)
        name = base["filename"]

        cloud_baseline = float(base.get("baseline_cloud_coverage", 1.0))
        valid_baseline = float(base.get("valid_pixels_percentage", 0.0))
        cloud_delta = float(cloud_deltas.get(name, 0.0))
        valid_delta = float(valid_deltas.get(name, 0.0))

        item["cloud_coverage_baseline"] = cloud_baseline
        item["valid_pixels_percentage_baseline"] = valid_baseline
        item["cloud_delta"] = cloud_delta
        item["cloud_delta_pp"] = cloud_delta * 100.0
        item["valid_pixels_delta"] = valid_delta
        item["valid_pixels_delta_pp"] = valid_delta * 100.0

        item["cloud_coverage"] = clip01(cloud_baseline + cloud_delta)
        item["valid_pixels_percentage"] = clip01(valid_baseline + valid_delta)
        item["effective_coverage"] = (
            float(item.get("geographic_coverage", 0.0))
            * item["valid_pixels_percentage"]
        )
        item["quality_factor"] = (
            (1.0 - item["cloud_coverage"])
            * item["valid_pixels_percentage"]
        )
        item["central_threshold"] = central_threshold

        if base.get("preprocess_status") != "ok":
            item.update(
                status="error",
                reason=base.get("preprocess_reason", "preprocess error"),
                **{"class": None},
            )
            all_items.append(item)
            continue

        ok, reason = suitability(
            item["geographic_coverage"],
            item["valid_pixels_percentage"],
            item["effective_coverage"],
            item["cloud_coverage"],
        )
        if not ok:
            item.update(status="rejected", reason=reason, **{"class": None})
            all_items.append(item)
            continue

        c = classify(item["effective_coverage"], central_threshold)
        item.update(status=f"accepted_{c}", reason="OK", **{"class": c})
        item["date"] = dt(item.get("date"))
        all_items.append(item)
        md[c].append(item)

    return all_items, md

def optimization_params(md, mosaics):
    out = {"image_catalog": [], "mosaic_groups": []}
    for c in ("central", "complement"):
        for img in md.get(c, []):
            d = img.get("date")
            out["image_catalog"].append({
                "filename": img["filename"],
                "class": c,
                "date": d.isoformat() if isinstance(d, datetime) else None,
                "orbit": img["orbit"],
                "geographic_coverage": img["geographic_coverage"],
                "effective_coverage": img["effective_coverage"],
                "cloud_coverage": img["cloud_coverage"],
                "quality_factor": (1.0 - img["cloud_coverage"]) * img.get("valid_pixels_percentage", 0.0),
            })
    for i, m in enumerate(mosaics, 1):
        out["mosaic_groups"].append({
            "group_id": f"mosaic_{i}",
            "type": m["type"],
            "images": m["component_images"],
            "estimated_coverage": m["estimated_coverage"],
            "target_coverage": m.get("target_coverage", MOSAIC_TARGET_COVERAGE),
            "target_reached": m.get("target_reached", False),
            "quality_factor": m.get("avg_quality_factor", 0.0),
            # Mantido como na 2.1.1 (fallback 1.0 antes do precalc).
            "avg_cloud_coverage": m.get("avg_cloud_coverage", 1.0),
            "time_window_start": m["time_window_start"],
            "time_window_end": m["time_window_end"],
            "contains_sar": m.get("contains_sar", False),
            "overlap_details": m.get("overlap_details", []),
        })
    return out


def image_geom_in_aoi(name, base_lookup, aoi_crs):
    item = base_lookup.get(name)
    if not item or not isinstance(item.get("bounds"), dict) or not item.get("crs"):
        return None
    b = item["bounds"]
    try:
        poly = box(b["left"], b["bottom"], b["right"], b["top"])
        if pyproj.CRS.from_user_input(item["crs"]) != pyproj.CRS.from_user_input(aoi_crs):
            tr = pyproj.Transformer.from_crs(item["crs"], aoi_crs, always_xy=True).transform
            poly = shapely_transform(tr, poly)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly if poly.is_valid and poly.area > 0 else None
    except Exception:
        return None


def filter_overlap(geoms, names, aoi, weights):
    # Mesma regra da 2.2-calc-area-2a2.py.
    if len(geoms) < 3:
        return geoms, names, weights
    aoi_area = aoi.area
    info = []
    for i, (g, n, w) in enumerate(zip(geoms, names, weights)):
        inter = g.intersection(aoi)
        info.append({
            "geom": g, "name": n, "weight": w, "cloud": w[1],
            "area": inter.area if not inter.is_empty else 0.0, "keep": True
        })
    for i in range(len(info)):
        if not info[i]["keep"]:
            continue
        for j in range(i + 1, len(info)):
            if not info[j]["keep"]:
                continue
            inter = info[i]["geom"].intersection(info[j]["geom"]).intersection(aoi)
            if inter.is_empty:
                continue
            smaller = min(info[i]["area"], info[j]["area"])
            if smaller <= 0:
                continue
            ratio = inter.area / smaller
            if ratio > 0.9:
                gi = info[i]["geom"].intersection(aoi)
                gj = info[j]["geom"].intersection(aoi)
                ui = gi.difference(gj).area / aoi_area if aoi_area > 0 else 0
                uj = gj.difference(gi).area / aoi_area if aoi_area > 0 else 0
                ki, kj = ui >= 0.05, uj >= 0.05
                if ki and kj:
                    pass
                elif ki:
                    info[j]["keep"] = False
                elif kj:
                    info[i]["keep"] = False
                    break
                elif info[i]["cloud"] <= info[j]["cloud"]:
                    info[j]["keep"] = False
                else:
                    info[i]["keep"] = False
                    break
    return (
        [x["geom"] for x in info if x["keep"]],
        [x["name"] for x in info if x["keep"]],
        [x["weight"] for x in info if x["keep"]],
    )


def precalc_for_cplex(params, base_catalog, aoi_gdf, aoi):
    result = copy.deepcopy(params)
    aoi_area = aoi.area
    if aoi_area <= 0:
        raise ValueError("AOI com área inválida")
    base_lookup = {x["filename"]: x for x in base_catalog}
    image_meta = {x["filename"]: x for x in params.get("image_catalog", [])}
    cache = {}

    for group in result.get("mosaic_groups", []):
        names = list(group.get("images", []))
        geoms, weights, valid_names = [], [], []
        total_area = 0.0
        for n in names:
            if n not in cache:
                cache[n] = image_geom_in_aoi(n, base_lookup, aoi_gdf.crs)
            g = cache[n]
            if g is None:
                continue
            valid_names.append(n)
            geoms.append(g)
            cloud = float(image_meta.get(n, {}).get("cloud_coverage", 0.0))
            weights.append((g.area, cloud))
            total_area += g.area

        if not geoms:
            group["geometric_coverage"] = 0.0
            group["avg_cloud_coverage"] = 1.0
            continue

        names = valid_names
        if len(geoms) >= 2:
            fg, fn, fw = filter_overlap(geoms, names, aoi, weights)
            if len(fn) < len(names):
                geoms, names, weights = fg, fn, fw
                group["images"] = names
                group["selected_by_overlap"] = True

        individual, aoi_geoms = [], []
        for g in geoms:
            inter = g.intersection(aoi)
            if not inter.is_empty:
                individual.append(inter.area)
                aoi_geoms.append(inter)
        total_individual = sum(individual)

        pairwise, total_pair = [], 0.0
        for i, j in itertools.combinations(range(len(geoms)), 2):
            inter = geoms[i].intersection(geoms[j]).intersection(aoi)
            if not inter.is_empty:
                area = inter.area
                pairwise.append({"images": (i, j), "area": area})
                total_pair += area

        union = unary_union(aoi_geoms)
        real_area = union.area if union else 0.0
        real_ratio = real_area / aoi_area if aoi_area else 0.0
        pie = min(total_individual - total_pair, aoi_area)
        ratio = pie / aoi_area

        group.update(
            geometric_coverage=ratio,
            geometric_coverage_m2=pie,
            total_individual_area=total_individual,
            total_pairwise_overlap=total_pair,
            real_coverage_area=real_area,
            real_coverage_ratio=real_ratio,
            pie_coverage_area=pie,
            pie_coverage_ratio=ratio,
            pairwise_intersections=pairwise,
        )

        try:
            if real_area > 0:
                weighted, considered = 0.0, []
                for g, (_, cloud) in zip(geoms, weights):
                    ag = g.intersection(aoi)
                    unique = ag.difference(unary_union(considered)) if considered else ag
                    considered.append(ag)
                    weighted += (unique.area if not unique.is_empty else 0.0) * cloud
                avg_cloud = weighted / real_area
            else:
                avg_cloud = sum(c for _, c in weights) / len(weights) if weights else 0.0
        except Exception:
            avg_cloud = (
                sum(a * c for a, c in weights) / total_area
                if total_area > 0 else
                (sum(c for _, c in weights) / len(weights) if weights else 0.0)
            )
        group["avg_cloud_coverage"] = clip01(avg_cloud)

    return result


def scenario_defs(
    catalog,
    mc_cloud_pp,
    mc_valid_pp,
    reps,
    master_seed,
    central_thresholds_pp,
    deterministic_cloud_pp=None,
):
    names = [
        x["filename"]
        for x in catalog
        if x.get("preprocess_status") == "ok"
    ]
    zero = {n: 0.0 for n in names}
    out = [{
        "scenario_id": "baseline",
        "kind": "baseline",
        "attribute": None,
        "amplitude_pp": 0.0,
        "rep": None,
        "seed": None,
        "central_threshold": CENTRAL_IMAGE_EFFECTIVE_COVERAGE_THRESHOLD,
        "cloud_deltas": dict(zero),
        "valid_deltas": dict(zero),
    }]

    # Mantido apenas como modo opcional de regressão com a versão anterior.
    for pp in deterministic_cloud_pp or []:
        f, t = pp / 100.0, token(pp)
        for direction, sign in (("minus", -1.0), ("plus", 1.0)):
            out.append({
                "scenario_id": f"det_cloud_{direction}_{t}pp",
                "kind": "deterministic_cloud",
                "attribute": "cloud_coverage",
                "direction": direction,
                "amplitude_pp": pp,
                "rep": None,
                "seed": None,
                "central_threshold": CENTRAL_IMAGE_EFFECTIVE_COVERAGE_THRESHOLD,
                "cloud_deltas": {n: sign * f for n in names},
                "valid_deltas": dict(zero),
            })

    for attribute_index, (attribute, amplitudes) in enumerate((
        ("cloud_coverage", mc_cloud_pp),
        ("valid_pixels_percentage", mc_valid_pp),
    )):
        for ai, pp in enumerate(amplitudes):
            f, t = pp / 100.0, token(pp)
            for rep in range(1, reps + 1):
                seed = (
                    master_seed
                    + (attribute_index + 1) * 1_000_000
                    + ai * 100_000
                    + rep
                )
                rng = np.random.default_rng(seed)
                vals = rng.uniform(-f, f, size=len(names))
                deltas = {n: float(v) for n, v in zip(names, vals)}
                out.append({
                    "scenario_id": (
                        f"mc_{'cloud' if attribute == 'cloud_coverage' else 'valid'}"
                        f"_amp_{t}pp_rep_{rep:03d}"
                    ),
                    "kind": "monte_carlo_uniform",
                    "attribute": attribute,
                    "amplitude_pp": pp,
                    "rep": rep,
                    "seed": seed,
                    "central_threshold": CENTRAL_IMAGE_EFFECTIVE_COVERAGE_THRESHOLD,
                    "cloud_deltas": (
                        deltas if attribute == "cloud_coverage" else dict(zero)
                    ),
                    "valid_deltas": (
                        deltas
                        if attribute == "valid_pixels_percentage"
                        else dict(zero)
                    ),
                })

    for pp in central_thresholds_pp:
        threshold = pp / 100.0
        if math.isclose(
            threshold,
            CENTRAL_IMAGE_EFFECTIVE_COVERAGE_THRESHOLD,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            continue
        out.append({
            "scenario_id": f"central_threshold_{token(pp)}pp",
            "kind": "central_threshold",
            "attribute": "central_threshold",
            "amplitude_pp": None,
            "rep": None,
            "seed": None,
            "central_threshold": threshold,
            "central_threshold_pp": pp,
            "cloud_deltas": dict(zero),
            "valid_deltas": dict(zero),
        })

    return out

def scenario_dir(root: Path, sc):
    kind = sc["kind"]
    if kind == "baseline":
        return root / "scenarios" / "baseline"
    if kind == "deterministic_cloud":
        return root / "scenarios" / "deterministic_cloud" / sc["scenario_id"]
    if kind == "central_threshold":
        return root / "scenarios" / "central_threshold" / sc["scenario_id"]
    if kind == "monte_carlo_uniform":
        attr = (
            "cloud"
            if sc.get("attribute") == "cloud_coverage"
            else "valid_pixels"
        )
        return (
            root
            / "scenarios"
            / "monte_carlo"
            / attr
            / f"amp_{token(sc['amplitude_pp'])}pp"
            / sc["scenario_id"]
        )
    raise ValueError(f"Tipo de cenário desconhecido: {kind}")

def run_scenario(state, sc, catalog, overlap_cache, root, aoi_gdf, aoi_geom, force):
    out = scenario_dir(root, sc)
    precalc_path = out / f"optimization_parameters-{state}-precalc.json"

    if precalc_path.is_file() and not force:
        manifest_path = out / "scenario.json"
        manifest_ok = False
        old_manifest = {}
        if manifest_path.is_file():
            try:
                old_manifest = load_json(manifest_path)
                manifest_ok = (
                    old_manifest.get("spatial_metrics_version")
                    == SPATIAL_METRICS_VERSION
                    and old_manifest.get("experiment_version")
                    == EXPERIMENT_VERSION
                )
            except Exception:
                manifest_ok = False

        if manifest_ok:
            return {
                "state": state,
                "scenario_id": sc["scenario_id"],
                "status": "SKIPPED_EXISTS",
                "kind": old_manifest.get("kind", sc["kind"]),
                "attribute": old_manifest.get("attribute", sc.get("attribute")),
                "amplitude_pp": old_manifest.get(
                    "amplitude_pp", sc.get("amplitude_pp")
                ),
                "central_threshold": old_manifest.get(
                    "central_threshold", sc.get("central_threshold")
                ),
                "central_threshold_pp": old_manifest.get(
                    "central_threshold_pp", sc.get("central_threshold_pp")
                ),
                "rep": old_manifest.get("rep", sc.get("rep")),
                "seed": old_manifest.get("seed", sc.get("seed")),
                "accepted": old_manifest.get("accepted"),
                "rejected": old_manifest.get("rejected"),
                "errors": old_manifest.get("errors"),
                "centrals": old_manifest.get("centrals"),
                "complements": old_manifest.get("complements"),
                "mosaics": old_manifest.get("mosaic_groups"),
                "mosaics_target_reached": old_manifest.get("mosaics_target_reached"),
                "mosaics_below_target": old_manifest.get("mosaics_below_target"),
                "precalc": str(precalc_path),
                "experiment_version": EXPERIMENT_VERSION,
                "spatial_metrics_version": SPATIAL_METRICS_VERSION,
            }

        logging.warning(
            "Cenário existente %s pertence a versão experimental "
            "antiga/desconhecida; recalculando.",
            sc["scenario_id"],
        )

    all_items, md = scenario_metadata(catalog, sc)
    mosaics = find_mosaics(md, overlap_cache)
    raw = optimization_params(md, mosaics)
    precalc = precalc_for_cplex(raw, catalog, aoi_gdf, aoi_geom)

    dump_json(out / "all_processed_images_log.json", all_items)
    dump_json(out / "optimization_parameters.json", raw)
    dump_json(precalc_path, precalc)

    accepted = sum(
        str(x.get("status", "")).startswith("accepted")
        for x in all_items
    )
    rejected = sum(x.get("status") == "rejected" for x in all_items)
    errors = sum(x.get("status") == "error" for x in all_items)
    centrals = len(md.get("central", []))
    complements = len(md.get("complement", []))
    mosaics_target_reached = sum(
        bool(m.get("target_reached")) for m in mosaics
    )
    mosaics_below_target = len(mosaics) - mosaics_target_reached

    attribute = sc.get("attribute")
    if attribute == "cloud_coverage":
        perturbation = (
            "cloud_s = clip(cloud_baseline + epsilon_i, 0, 1)"
        )
        overlap_perturbation = (
            "cloud_overlap_s = clip(cloud_overlap_baseline + epsilon_i, 0, 1)"
        )
    elif attribute == "valid_pixels_percentage":
        perturbation = (
            "valid_s = clip(valid_baseline + epsilon_i, 0, 1); "
            "effective_s = geographic_coverage * valid_s"
        )
        overlap_perturbation = (
            "cloud_overlap unchanged; valid_s propagates to quality factors"
        )
    elif attribute == "central_threshold":
        perturbation = "central_threshold changed; observational attributes unchanged"
        overlap_perturbation = "unchanged"
    else:
        perturbation = "baseline"
        overlap_perturbation = "baseline"

    manifest = {
        "experiment_version": EXPERIMENT_VERSION,
        "spatial_metrics_version": SPATIAL_METRICS_VERSION,
        "state": state,
        "scenario_id": sc["scenario_id"],
        "kind": sc["kind"],
        "attribute": attribute,
        "amplitude_pp": sc.get("amplitude_pp"),
        "direction": sc.get("direction"),
        "rep": sc.get("rep"),
        "seed": sc.get("seed"),
        "central_threshold": sc.get(
            "central_threshold",
            CENTRAL_IMAGE_EFFECTIVE_COVERAGE_THRESHOLD,
        ),
        "central_threshold_pp": sc.get("central_threshold_pp"),
        "perturbation": perturbation,
        "overlap_perturbation": overlap_perturbation,
        "accepted": accepted,
        "rejected": rejected,
        "errors": errors,
        "centrals": centrals,
        "complements": complements,
        "mosaic_groups": len(precalc.get("mosaic_groups", [])),
        "mosaic_target_coverage": MOSAIC_TARGET_COVERAGE,
        "mosaics_target_reached": mosaics_target_reached,
        "mosaics_below_target": mosaics_below_target,
        "cplex_ready_file": str(precalc_path),
    }
    dump_json(out / "scenario.json", manifest)

    return {
        "state": state,
        "scenario_id": sc["scenario_id"],
        "status": "OK",
        "kind": sc["kind"],
        "attribute": attribute,
        "amplitude_pp": sc.get("amplitude_pp"),
        "central_threshold": sc.get(
            "central_threshold",
            CENTRAL_IMAGE_EFFECTIVE_COVERAGE_THRESHOLD,
        ),
        "central_threshold_pp": sc.get("central_threshold_pp"),
        "rep": sc.get("rep"),
        "seed": sc.get("seed"),
        "accepted": accepted,
        "rejected": rejected,
        "errors": errors,
        "centrals": centrals,
        "complements": complements,
        "mosaics": len(precalc.get("mosaic_groups", [])),
        "mosaics_target_reached": mosaics_target_reached,
        "mosaics_below_target": mosaics_below_target,
        "precalc": str(precalc_path),
        "experiment_version": EXPERIMENT_VERSION,
        "spatial_metrics_version": SPATIAL_METRICS_VERSION,
    }

def float_list(values):
    return [] if values is None else [float(x.replace(",", ".")) for x in values]


def write_summaries(root: Path, index: list[dict[str, Any]]) -> None:
    summary_dir = root / "summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)

    raw_fields = [
        "state", "scenario_id", "status", "kind", "attribute",
        "amplitude_pp", "central_threshold", "central_threshold_pp",
        "rep", "seed", "accepted", "rejected", "errors",
        "centrals", "complements", "mosaics",
        "mosaics_target_reached", "mosaics_below_target", "precalc",
    ]
    with (summary_dir / "scenario_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=raw_fields)
        w.writeheader()
        for row in index:
            w.writerow({k: row.get(k) for k in raw_fields})

    mc_groups = defaultdict(list)
    for row in index:
        if row.get("kind") != "monte_carlo_uniform":
            continue
        if row.get("mosaics") is None:
            continue
        key = (row.get("state"), row.get("attribute"), row.get("amplitude_pp"))
        mc_groups[key].append(row)

    mc_fields = [
        "state", "attribute", "amplitude_pp", "n",
        "mosaics_mean", "mosaics_std", "mosaics_min", "mosaics_max",
        "target_reached_mean", "target_reached_std",
        "accepted_mean", "accepted_std",
        "centrals_mean", "centrals_std",
        "complements_mean", "complements_std",
    ]
    with (summary_dir / "monte_carlo_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=mc_fields)
        w.writeheader()
        for (state, attribute, amplitude), rows in sorted(
            mc_groups.items(), key=lambda x: (str(x[0][0]), str(x[0][1]), float(x[0][2]))
        ):
            def arr(field):
                return np.array(
                    [float(r[field]) for r in rows if r.get(field) is not None],
                    dtype=float,
                )
            mosaics = arr("mosaics")
            target_reached = arr("mosaics_target_reached")
            accepted = arr("accepted")
            centrals = arr("centrals")
            complements = arr("complements")
            def mean(a):
                return float(np.mean(a)) if a.size else None
            def std(a):
                return float(np.std(a, ddof=1)) if a.size > 1 else 0.0 if a.size else None
            w.writerow({
                "state": state,
                "attribute": attribute,
                "amplitude_pp": amplitude,
                "n": len(rows),
                "mosaics_mean": mean(mosaics),
                "mosaics_std": std(mosaics),
                "mosaics_min": float(np.min(mosaics)) if mosaics.size else None,
                "mosaics_max": float(np.max(mosaics)) if mosaics.size else None,
                "target_reached_mean": mean(target_reached),
                "target_reached_std": std(target_reached),
                "accepted_mean": mean(accepted),
                "accepted_std": std(accepted),
                "centrals_mean": mean(centrals),
                "centrals_std": std(centrals),
                "complements_mean": mean(complements),
                "complements_std": std(complements),
            })

    central_fields = [
        "state", "scenario_id", "central_threshold_pp",
        "accepted", "centrals", "complements", "mosaics",
        "mosaics_target_reached", "mosaics_below_target", "precalc",
    ]
    with (summary_dir / "central_threshold_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=central_fields)
        w.writeheader()
        baseline = next(
            (r for r in index if r.get("kind") == "baseline"),
            None,
        )
        if baseline is not None:
            base_row = dict(baseline)
            base_row["central_threshold_pp"] = (
                CENTRAL_IMAGE_EFFECTIVE_COVERAGE_THRESHOLD * 100.0
            )
            w.writerow({k: base_row.get(k) for k in central_fields})
        for row in index:
            if row.get("kind") == "central_threshold":
                w.writerow({k: row.get(k) for k in central_fields})


def args():
    p = argparse.ArgumentParser(
        description=(
            "Fase 1 2.1.1 + Monte Carlo em nuvem/pixels válidos + "
            "sensibilidade do limiar central + métricas CRS-safe + CPLEX-ready"
        )
    )
    p.add_argument("--state", required=True, help="AL, BA, MT, MG-SP-RJ, PI-PE-CE ou RS")
    p.add_argument("--zip-dir", default=None, help=r"Padrão: F:\Downloads\<STATE>\products")
    p.add_argument("--aoi", default=None)
    p.add_argument(
        "--output-dir",
        default=None,
        help=r"Padrão: F:\Downloads\<STATE>\heuristic_sensitivity_v214",
    )
    p.add_argument("--max-products", type=int, default=0)
    p.add_argument(
        "--mc-cloud-pp",
        nargs="*",
        default=[str(x) for x in DEFAULT_MC_PP],
        help="Amplitudes Monte Carlo para cobertura de nuvens, em p.p.",
    )
    p.add_argument(
        "--mc-valid-pp",
        nargs="*",
        default=[str(x) for x in DEFAULT_MC_PP],
        help="Amplitudes Monte Carlo para proporção de pixels válidos, em p.p.",
    )
    p.add_argument(
        "--central-thresholds-pp",
        nargs="*",
        default=[str(x) for x in DEFAULT_CENTRAL_THRESHOLDS_PP],
        help="Limiar de cobertura efetiva para centralidade, em porcentagem.",
    )
    p.add_argument(
        "--deterministic-cloud-pp",
        "--deterministic-pp",
        dest="deterministic_cloud_pp",
        nargs="*",
        default=[],
        help="Opcional/regressão: cenários determinísticos de nuvem ±p.p.",
    )
    p.add_argument("--mc-reps", type=int, default=30)
    p.add_argument("--seed", type=int, default=20260919)
    p.add_argument("--reuse-base", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--delete-mask-cache-after-overlap", action="store_true")
    p.add_argument("--force", action="store_true")
    return p.parse_args()

def main():
    a = args()
    state = a.state.upper()
    aoi_path = resolve_aoi(state, a.aoi)
    zip_dir = Path(a.zip_dir) if a.zip_dir else DEFAULT_DOWNLOAD_ROOT / state / "products"
    root = Path(a.output_dir) if a.output_dir else DEFAULT_DOWNLOAD_ROOT / state / "heuristic_sensitivity_v214"
    base = root / "base"
    base.mkdir(parents=True, exist_ok=True)
    cat_path, ov_path = base / "preprocessed_catalog.json", base / "overlap_cache.json"

    aoi_gdf, aoi_wgs, aoi_geom = load_aoi(aoi_path)
    logging.info("AREA=%s | ZIP=%s | AOI=%s | OUT=%s", state, zip_dir, aoi_path, root)

    if a.reuse_base and cat_path.is_file() and ov_path.is_file():
        logging.info(
            "Reutilizando base existente e verificando métricas espaciais."
        )
        catalog = load_json(cat_path)
        overlap_cache = load_json(ov_path)

        catalog, repaired_count = normalize_catalog_spatial_metrics(
            catalog,
            aoi_wgs,
        )

        if repaired_count:
            logging.warning(
                "CORREÇÃO CRS/ÁREA: %d produto(s) do catálogo antigo "
                "foram recalculados a partir de bounds + CRS, sem reler TCI.",
                repaired_count,
            )
            dump_json(cat_path, catalog)
        else:
            logging.info(
                "Catálogo já usa %s.",
                SPATIAL_METRICS_VERSION,
            )
    else:
        if not zip_dir.is_dir():
            raise FileNotFoundError(zip_dir)

        catalog = build_catalog(
            zip_dir,
            aoi_wgs,
            base,
            a.max_products,
        )
        dump_json(cat_path, catalog)

        overlap_cache = build_overlap_cache(
            catalog,
            MOSAIC_TIME_WINDOW_DAYS,
        )
        dump_json(ov_path, overlap_cache)

    ok = sum(x.get("preprocess_status") == "ok" for x in catalog)

    # Validação explícita para evitar outro erro silencioso.
    bad_spatial = []
    for item in catalog:
        if item.get("preprocess_status") != "ok":
            continue

        geo = float(item.get("geographic_coverage", -1.0))
        valid = float(item.get("valid_pixels_percentage", -1.0))
        eff = float(item.get("effective_coverage", -1.0))

        if not (
            0.0 <= geo <= 1.0
            and 0.0 <= valid <= 1.0
            and 0.0 <= eff <= 1.0
        ):
            bad_spatial.append(
                (
                    item.get("filename"),
                    geo,
                    valid,
                    eff,
                )
            )

    if bad_spatial:
        raise RuntimeError(
            "Métricas espaciais inválidas detectadas: "
            f"{bad_spatial[:5]}"
        )

    dump_json(base / "base_manifest.json", {
        "experiment_version": EXPERIMENT_VERSION,
        "state": state, "aoi": str(aoi_path), "zip_dir": str(zip_dir),
        "products_total": len(catalog), "products_ok": ok, "products_failed": len(catalog) - ok,
        "overlap_pairs": overlap_cache.get("pair_count", 0),
        "spatial_metrics_version": SPATIAL_METRICS_VERSION,
        "spatial_area_rule": (
            "area(AOI ∩ footprint) / area(AOI), com numerador e denominador "
            "no mesmo CRS; CRS geográfico usa EPSG:6933 equal-area"
        ),
        "constants": {
            "MOSAIC_MIN_CONTRIBUTION_THRESHOLD": MOSAIC_MIN_CONTRIBUTION_THRESHOLD,
            "MOSAIC_TARGET_COVERAGE": MOSAIC_TARGET_COVERAGE,
            "CENTRAL_IMAGE_EFFECTIVE_COVERAGE_THRESHOLD": CENTRAL_IMAGE_EFFECTIVE_COVERAGE_THRESHOLD,
            "COMPLEMENT_IMAGE_MIN_GEOGRAPHIC_COVERAGE_THRESHOLD": COMPLEMENT_IMAGE_MIN_GEOGRAPHIC_COVERAGE_THRESHOLD,
            "MOSAIC_TIME_WINDOW_DAYS": MOSAIC_TIME_WINDOW_DAYS,
            "MAX_CLOUD_COVERAGE_THRESHOLD": MAX_CLOUD_COVERAGE_THRESHOLD,
            "OVERLAP_QUALITY_WEIGHT": OVERLAP_QUALITY_WEIGHT,
        },
        "preprocessed_catalog_sha256": sha256(cat_path),
        "overlap_cache_sha256": sha256(ov_path),
        "baseline_source": "external_utils/2.1.1-main-greedy-plots.py",
        "sensitivity_plan": {
            "monte_carlo_attributes": [
                "cloud_coverage",
                "valid_pixels_percentage",
            ],
            "mc_pp": DEFAULT_MC_PP,
            "mc_reps_default": 30,
            "central_thresholds_pp_default": DEFAULT_CENTRAL_THRESHOLDS_PP,
            "time_window_days_fixed": MOSAIC_TIME_WINDOW_DAYS,
        },
        "precalc_source": "external_utils/2.2-calc-area-2a2.py",
    })

    if a.delete_mask_cache_after_overlap:
        m = base / "mask_cache"
        if m.exists():
            shutil.rmtree(m)

    if a.prepare_only:
        logging.info("Base preparada. Encerrando por --prepare-only.")
        return

    if a.mc_reps < 0:
        raise ValueError("--mc-reps deve ser >= 0")

    scenarios = scenario_defs(
        catalog,
        float_list(a.mc_cloud_pp),
        float_list(a.mc_valid_pp),
        a.mc_reps,
        a.seed,
        float_list(a.central_thresholds_pp),
        deterministic_cloud_pp=float_list(a.deterministic_cloud_pp),
    )
    logging.info(
        "Cenários: %d | MC nuvem=%s | MC pixels válidos=%s | centralidade=%s",
        len(scenarios),
        a.mc_cloud_pp,
        a.mc_valid_pp,
        a.central_thresholds_pp,
    )
    base_lookup = {item["filename"]: item for item in catalog}
    image_geom_cache = {}
    mosaic_geom_cache = {}
    pair_geometry_cache = {}

    index = []
    for i, sc in enumerate(scenarios, 1):
        logging.info("[SCENARIO %d/%d] %s", i, len(scenarios), sc["scenario_id"])
        r = run_scenario(state, sc, catalog, overlap_cache, root, aoi_gdf, aoi_geom, a.force)

        # Calcula as intersecoes entre os mosaicos candidatos.
        process_precalc(
            precalc_path=Path(r["precalc"]),
            area=state,
            base_lookup=base_lookup,
            aoi_crs=aoi_gdf.crs,
            aoi_geom=aoi_geom,
            image_geom_cache=image_geom_cache,
            mosaic_geom_cache=mosaic_geom_cache,
            pair_geometry_cache=pair_geometry_cache,
            max_workers=4,
            dry_run=False,
            backup=False,
            force=False,
        )

        index.append(r)
        dump_json(root / "scenario_index.json", index)
        write_summaries(root, index)
        logging.info(
            "  %s | attr=%s accepted=%s central=%s complement=%s mosaics=%s",
            r["status"],
            r.get("attribute", "-"),
            r.get("accepted", "-"),
            r.get("centrals", "-"),
            r.get("complements", "-"),
            r.get("mosaics", "-"),
        )

    write_summaries(root, index)
    logging.info("CONCLUÍDO. Índice: %s", root / "scenario_index.json")
    logging.info("Resumos: %s", root / "summaries")
    logging.info("Depois de validar os *-precalc.json, os ZIPs Sentinel podem ser apagados.")


if __name__ == "__main__":
    main()
