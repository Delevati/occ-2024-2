#!/usr/bin/env python3
"""
Sentinel-2 L2A: batch não interativo + STAC adaptativo + OData + Nodes().

Consulta TODOS os produtos Sentinel-2 L2A que intersectam uma AOI e,
em vez de baixar o SAFE completo, baixa somente os três artefatos usados
atualmente pela Fase 1:

    MTD_MSIL2A.xml
    MSK_CLDPRB_20m.jp2
    *_TCI_10m.jp2

Por padrão, cria um "mini SAFE ZIP" contendo somente esses três arquivos,
preservando a árvore interna do SAFE. Isso mantém compatibilidade com o
safe_extract() atual da Fase 1, que procura esses arquivos por sufixo.

Modos:
    --output-mode mini-zip   -> padrão; cria <produto>.SAFE.zip mínimo
    --output-mode nodes      -> mantém a árvore .SAFE mínima em disco
    --output-mode both       -> mantém árvore e mini ZIP
    --catalog-only           -> só consulta catálogo
    --inspect-nodes          -> resolve os Nodes, sem baixar conteúdo

Credenciais:
    CDSE_USER ou CDSE_USERNAME
    CDSE_PASSWORD
    CDSE_TOTP  # opcional
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import os
import random
import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box, mapping, shape
from shapely.ops import unary_union

import certifi
import geopandas as gpd
import pandas as pd
import requests
from dotenv import load_dotenv


DEFAULT_APA_INPUT_ROOT = Path(
    r"E:\5.coverage_otimization\occ-2024-2\code\APA-input"
)
DEFAULT_RECAPTURE_ROOT = DEFAULT_APA_INPUT_ROOT / "recapture"
DEFAULT_DOWNLOAD_DIR = r"F:\Downloads"
DEFAULT_REPORT = "relatorio_downloads_nodes.csv"
DEFAULT_BATCH_SUMMARY = "batch_summary.csv"
DEFAULT_START = "2024-08-13"
DEFAULT_END = "2025-04-13"

# Regiões do estudo.
#
# Observação importante:
# o caso Pantanal foi historicamente salvo no repositório como "MG",
# mas a região correta do estudo é MT (Mato Grosso). O resolvedor abaixo
# prefere caminhos/nome MT quando existirem e aceita o caminho legado MG
# apenas como fallback de compatibilidade, sem rotular a saída como MG.
STUDY_AOI_CANDIDATES: dict[str, tuple[Path, ...]] = {
    "AL": (
        DEFAULT_RECAPTURE_ROOT / "AL" / "multi-polygon-reproj.shp",
    ),
    "BA": (
        DEFAULT_RECAPTURE_ROOT / "BA" / "ucs_bahia_31984.shp",
    ),
    "MT": (
        DEFAULT_RECAPTURE_ROOT / "MT" / "ucs_pantanal_mt_31981.shp",
        DEFAULT_RECAPTURE_ROOT / "MT" / "ucs_pantanal_mg_31981.shp",
        DEFAULT_RECAPTURE_ROOT / "MG" / "ucs_pantanal_mg_31981.shp",
    ),
    "MG-SP-RJ": (
        DEFAULT_RECAPTURE_ROOT / "MG-SP-RJ" / "APA_Mantiqueira_mgrjsp_31983.shp",
    ),
    "PI-PE-CE": (
        DEFAULT_RECAPTURE_ROOT / "PI-PE-CE" / "ucs_pe-pi-ce_31984.shp",
    ),
    "RS": (
        DEFAULT_RECAPTURE_ROOT / "RS" / "ibirapuita_31982.shp",
    ),
}

DEFAULT_STUDY_AREAS = (
    "AL",
    "BA",
    "MT",
    "MG-SP-RJ",
    "PI-PE-CE",
    "RS",
)

COLLECTION = "SENTINEL-2"
PRODUCT_TYPE = "S2MSI2A"

STAC_SEARCH_URL = "https://stac.dataspace.copernicus.eu/v1/search"
STAC_COLLECTION = "sentinel-2-l2a"
STAC_PAGE_LIMIT = 200

ODATA_BASE = "https://catalogue.dataspace.copernicus.eu/odata/v1"
CATALOGUE_URL = f"{ODATA_BASE}/Products"
ODATA_FILTER_LIST_URL = f"{ODATA_BASE}/Products/OData.CSC.FilterList"
DOWNLOAD_BASE = "https://download.dataspace.copernicus.eu/odata/v1"
TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
    "protocol/openid-connect/token"
)

PAGE_SIZE = 1000
ODATA_FILTERLIST_BATCH = 100
DEFAULT_WORKERS = 3
REQUEST_TIMEOUT = 120
DOWNLOAD_CHUNK_SIZE = 1024 * 1024
MAX_ATTEMPTS = 10
NON_JSON_MAX_ATTEMPTS = 1
STAC_TARGET_REQUEST_BYTES = 7000
STAC_MAX_SPLIT_DEPTH = 10
STAC_MIN_SPAN_DEG = 0.0005
RETRYABLE_HTTP_STATUS = {408, 413, 429, 500, 502, 503, 504}

REQUIRED_SUFFIXES = (
    "MTD_MSIL2A.xml",
    "MSK_CLDPRB_20m.jp2",
    "TCI_10m.jp2",
)

PRIORITY_DIR_NAMES = {
    "GRANULE": 0,
    "QI_DATA": 1,
    "IMG_DATA": 2,
    "R10M": 3,
}


@dataclass(frozen=True)
class AOI:
    geometry: Polygon | MultiPolygon
    feature_count: int
    polygon_part_count: int
    source_crs: str
    wkt_chars: int


@dataclass(frozen=True)
class NodeFile:
    product_id: str
    product_name: str
    suffix: str
    node_name: str
    relative_path: str
    value_url: str
    content_length: int | None


@dataclass
class ProductResult:
    product_id: str
    product_name: str
    status: str
    message: str
    output_path: str | None
    nodes: list[NodeFile]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Execução massiva e não interativa do catálogo/download seletivo "
            "Sentinel-2 L2A para as AOIs do estudo."
        )
    )

    parser.add_argument(
        "--areas",
        nargs="+",
        default=None,
        help=(
            "Subconjunto das regiões do estudo. "
            "Ex.: --areas RS BA MT. "
            "Sem esta opção, processa AL BA MT MG-SP-RJ PI-PE-CE RS."
        ),
    )
    parser.add_argument(
        "--geometry",
        action="append",
        default=None,
        help=(
            "AOI adicional/customizada SHP/KML. Pode ser repetido. "
            "Ao usar --geometry, as AOIs informadas são adicionadas às --areas."
        ),
    )
    parser.add_argument(
        "--apa-input-root",
        default=str(DEFAULT_APA_INPUT_ROOT),
        help=(
            "Raiz APA-input. Padrão: "
            r"E:\5.coverage_otimization\occ-2024-2\code\APA-input"
        ),
    )

    parser.add_argument("--download-dir", default=DEFAULT_DOWNLOAD_DIR)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--batch-summary", default=DEFAULT_BATCH_SUMMARY)
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)

    parser.add_argument(
        "--catalog-backend",
        choices=("auto", "stac", "odata-bbox"),
        default="auto",
    )
    parser.add_argument(
        "--catalog-only",
        action="store_true",
        help="Somente catálogo para todas as AOIs selecionadas.",
    )
    parser.add_argument(
        "--inspect-nodes",
        action="store_true",
        help="Resolve os Nodes sem baixar conteúdo.",
    )
    parser.add_argument(
        "--output-mode",
        choices=("mini-zip", "nodes", "both"),
        default="mini-zip",
    )
    parser.add_argument(
        "--max-products",
        type=int,
        default=0,
        help="0 = todos; >0 limita produtos por AOI para teste.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Refaz saídas válidas já existentes.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Interrompe o batch se uma AOI falhar por completo.",
    )
    parser.add_argument(
        "--no-shared-cache",
        action="store_true",
        help=(
            "Desativa cache compartilhado dos mini-ZIPs entre AOIs. "
            "Por padrão, produto repetido é baixado uma única vez."
        ),
    )
    return parser.parse_args()

def load_environment() -> None:
    script_env = Path(__file__).resolve().parent / ".env"
    if script_env.exists():
        load_dotenv(script_env)
    else:
        load_dotenv()


def parse_date(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def iso_odata(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _make_valid_polygonal(geom):
    """Mantém somente componentes poligonais; nunca usa convex hull."""
    if geom is None or geom.is_empty:
        return None

    if not geom.is_valid:
        try:
            from shapely import make_valid
            geom = make_valid(geom)
        except (ImportError, AttributeError):
            geom = geom.buffer(0)

    if geom is None or geom.is_empty:
        return None

    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom

    if isinstance(geom, GeometryCollection):
        parts = []
        for child in geom.geoms:
            fixed = _make_valid_polygonal(child)
            if isinstance(fixed, Polygon):
                parts.append(fixed)
            elif isinstance(fixed, MultiPolygon):
                parts.extend(list(fixed.geoms))

        if not parts:
            return None

        return unary_union(parts)

    return None


def polygon_parts(geom) -> list[Polygon]:
    if isinstance(geom, Polygon):
        return [geom]

    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)

    if isinstance(geom, GeometryCollection):
        result: list[Polygon] = []
        for child in geom.geoms:
            result.extend(polygon_parts(child))
        return result

    return []


def load_aoi(file_path: str | Path) -> AOI:
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".shp":
        gdf = gpd.read_file(path)
    elif ext == ".kml":
        gdf = gpd.read_file(path, driver="KML")
    else:
        raise ValueError(f"Formato '{ext}' não suportado. Use SHP ou KML.")

    if gdf.empty:
        raise ValueError(f"Nenhuma feição encontrada em {path}")
    if gdf.crs is None:
        raise ValueError(f"O arquivo {path} não possui CRS definido.")

    source_crs = str(gdf.crs)
    feature_count = len(gdf)

    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    if gdf.empty:
        raise ValueError("O arquivo não contém geometrias válidas.")

    gdf = gdf.to_crs(epsg=4326)

    valid_parts = []
    for geom in gdf.geometry:
        fixed = _make_valid_polygonal(geom)
        if fixed is not None and not fixed.is_empty:
            valid_parts.append(fixed)

    if not valid_parts:
        raise ValueError("Nenhuma geometria poligonal utilizável foi encontrada.")

    combined = _make_valid_polygonal(unary_union(valid_parts))
    if combined is None or combined.is_empty:
        raise ValueError("A união das geometrias da AOI resultou vazia.")

    parts = polygon_parts(combined)
    if not parts:
        raise ValueError(
            f"Geometria final inesperada: {combined.geom_type}"
        )

    final_geom = unary_union(parts)
    if not isinstance(final_geom, (Polygon, MultiPolygon)):
        final_geom = MultiPolygon(parts)

    return AOI(
        geometry=final_geom,
        feature_count=feature_count,
        polygon_part_count=len(polygon_parts(final_geom)),
        source_crs=source_crs,
        wkt_chars=len(final_geom.wkt),
    )


def retry_delay(
    attempt: int,
    response: requests.Response | None = None,
) -> float:
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return min(60.0, max(0.0, float(retry_after)))
            except ValueError:
                pass

    base = min(60.0, float(2 ** min(attempt, 6)))
    return min(60.0, base * (1.0 + random.random() * 0.20))


def request_json(
    session: requests.Session,
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    label: str,
) -> dict[str, Any]:
    """
    Faz request JSON com retry de transporte/HTTP.

    Respostas 2xx vazias ou não-JSON recebem tratamento separado:
    - imprime status, Content-Type, tamanho e início do corpo;
    - tenta no máximo NON_JSON_MAX_ATTEMPTS;
    - depois falha para permitir o fallback STAC -> OData BBOX.
    """
    last_error: Exception | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        response: requests.Response | None = None

        try:
            response = session.request(
                method=method,
                url=url,
                params=params,
                json=json_body,
                timeout=REQUEST_TIMEOUT,
                verify=certifi.where(),
            )

            if response.status_code in RETRYABLE_HTTP_STATUS:
                if attempt == MAX_ATTEMPTS:
                    response.raise_for_status()

                delay = retry_delay(attempt, response)
                print(
                    f"[{label}] HTTP {response.status_code}; "
                    f"tentativa {attempt}/{MAX_ATTEMPTS}; "
                    f"repetindo em {delay:.1f}s."
                )
                time.sleep(delay)
                continue

            response.raise_for_status()

            content_type = response.headers.get("Content-Type", "")
            raw = response.content or b""

            if not raw.strip():
                last_error = RuntimeError(
                    f"[{label}] HTTP {response.status_code} com corpo vazio; "
                    f"Content-Type={content_type!r}"
                )

                print(
                    f"[{label}] resposta 2xx vazia: "
                    f"status={response.status_code}, "
                    f"Content-Type={content_type!r}, bytes={len(raw)}."
                )

                if attempt >= NON_JSON_MAX_ATTEMPTS:
                    raise last_error

                delay = retry_delay(attempt, response)
                print(
                    f"[{label}] repetindo resposta não-JSON em "
                    f"{delay:.1f}s ({attempt}/{NON_JSON_MAX_ATTEMPTS})."
                )
                time.sleep(delay)
                continue

            try:
                payload = response.json()
            except requests.exceptions.JSONDecodeError as exc:
                preview = response.text[:500].replace("\r", " ").replace("\n", " ")
                last_error = RuntimeError(
                    f"[{label}] HTTP {response.status_code} não retornou JSON; "
                    f"Content-Type={content_type!r}; bytes={len(raw)}; "
                    f"início={preview!r}"
                )

                print(
                    f"[{label}] resposta 2xx não-JSON: "
                    f"status={response.status_code}, "
                    f"Content-Type={content_type!r}, bytes={len(raw)}, "
                    f"início={preview!r}"
                )

                if attempt >= NON_JSON_MAX_ATTEMPTS:
                    raise last_error from exc

                delay = retry_delay(attempt, response)
                print(
                    f"[{label}] repetindo resposta não-JSON em "
                    f"{delay:.1f}s ({attempt}/{NON_JSON_MAX_ATTEMPTS})."
                )
                time.sleep(delay)
                continue

            if not isinstance(payload, dict):
                raise RuntimeError(
                    f"[{label}] resposta JSON não é um objeto."
                )

            return payload

        except (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ) as exc:
            last_error = exc

            if attempt == MAX_ATTEMPTS:
                break

            delay = retry_delay(attempt, response)
            print(
                f"[{label}] {type(exc).__name__}: {exc}; "
                f"tentativa {attempt}/{MAX_ATTEMPTS}; "
                f"repetindo em {delay:.1f}s."
            )
            time.sleep(delay)

        except requests.exceptions.RequestException:
            raise

    raise RuntimeError(
        f"[{label}] falha após {MAX_ATTEMPTS} tentativas."
    ) from last_error

def request_json_with_retry(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    label: str,
) -> dict[str, Any]:
    """Compatibilidade com a camada Nodes() existente."""
    return request_json(
        session,
        "GET",
        url,
        params=params,
        label=label,
    )


def stac_datetime_range(start_date: str, end_date: str) -> str:
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")

    if end_dt < start_dt:
        raise ValueError("A data final deve ser igual ou posterior à inicial.")

    return (
        f"{start_dt:%Y-%m-%d}T00:00:00Z/"
        f"{end_dt:%Y-%m-%d}T23:59:59Z"
    )


def _stac_next_link(payload: dict[str, Any]) -> dict[str, Any] | None:
    links = payload.get("links") or []

    if not isinstance(links, list):
        return None

    for link in links:
        if isinstance(link, dict) and link.get("rel") == "next":
            return link

    return None


def _stac_request_body(
    geom: Polygon,
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    return {
        "collections": [STAC_COLLECTION],
        "datetime": stac_datetime_range(start_date, end_date),
        "intersects": mapping(geom),
        "limit": STAC_PAGE_LIMIT,
        "fields": {"exclude": ["assets"]},
    }


def _stac_body_size_bytes(
    geom: Polygon,
    start_date: str,
    end_date: str,
) -> int:
    body = _stac_request_body(geom, start_date, end_date)
    return len(
        json.dumps(
            body,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )


def _split_polygon_once(geom: Polygon) -> list[Polygon]:
    minx, miny, maxx, maxy = geom.bounds
    width = maxx - minx
    height = maxy - miny

    if max(width, height) <= STAC_MIN_SPAN_DEG:
        return []

    if width >= height:
        mid = (minx + maxx) / 2.0
        cells = (
            box(minx, miny, mid, maxy),
            box(mid, miny, maxx, maxy),
        )
    else:
        mid = (miny + maxy) / 2.0
        cells = (
            box(minx, miny, maxx, mid),
            box(minx, mid, maxx, maxy),
        )

    pieces: list[Polygon] = []

    for cell in cells:
        clipped = geom.intersection(cell)
        if clipped.is_empty:
            continue

        for part in polygon_parts(clipped):
            if part.is_empty or part.area <= 0:
                continue
            pieces.append(part)

    if len(pieces) <= 1:
        return []

    return pieces


def _prepare_stac_chunks(
    geom: Polygon,
    start_date: str,
    end_date: str,
    *,
    depth: int = 0,
) -> list[Polygon]:
    size = _stac_body_size_bytes(geom, start_date, end_date)

    if size <= STAC_TARGET_REQUEST_BYTES:
        return [geom]

    if depth >= STAC_MAX_SPLIT_DEPTH:
        return [geom]

    children = _split_polygon_once(geom)
    if not children:
        return [geom]

    result: list[Polygon] = []

    for child in children:
        result.extend(
            _prepare_stac_chunks(
                child,
                start_date,
                end_date,
                depth=depth + 1,
            )
        )

    return result


def _is_stac_waf_rejection(exc: Exception) -> bool:
    message = str(exc).lower()

    return any(
        marker in message
        for marker in (
            "não retornou json",
            "corpo vazio",
            "request rejected",
            "text/html",
            "resposta 2xx não-json",
        )
    )


def _query_stac_geometry(
    session: requests.Session,
    geom: Polygon,
    start_date: str,
    end_date: str,
    *,
    label: str,
) -> list[dict[str, Any]]:
    body = _stac_request_body(geom, start_date, end_date)

    features: list[dict[str, Any]] = []
    seen: set[str] = set()

    method = "POST"
    url = STAC_SEARCH_URL
    current_body: dict[str, Any] | None = body
    page = 0

    while True:
        page += 1

        payload = request_json(
            session,
            method,
            url,
            json_body=current_body if method == "POST" else None,
            label=f"{label} página {page}",
        )

        page_features = payload.get("features", [])
        if not isinstance(page_features, list):
            raise RuntimeError(
                f"[{label}] resposta STAC sem lista 'features'."
            )

        for item in page_features:
            if not isinstance(item, dict):
                continue

            item_id = str(item.get("id") or "")
            if item_id and item_id not in seen:
                seen.add(item_id)
                features.append(item)

        print(
            f"[{label}] página {page}: {len(page_features)} itens; "
            f"{len(features)} únicos no fragmento."
        )

        next_link = _stac_next_link(payload)
        if not next_link:
            break

        href = next_link.get("href")
        if not href:
            raise RuntimeError(f"[{label}] link STAC 'next' sem href.")

        method = str(next_link.get("method") or "GET").upper()
        url = str(href)

        if method == "POST":
            next_body = next_link.get("body")

            if isinstance(next_body, dict):
                current_body = next_body
            else:
                method = "GET"
                current_body = None
        else:
            current_body = None

    return features


def _query_stac_geometry_adaptive(
    session: requests.Session,
    geom: Polygon,
    start_date: str,
    end_date: str,
    *,
    label: str,
    depth: int = 0,
) -> list[dict[str, Any]]:
    try:
        return _query_stac_geometry(
            session,
            geom,
            start_date,
            end_date,
            label=label,
        )

    except Exception as exc:
        if (
            not _is_stac_waf_rejection(exc)
            or depth >= STAC_MAX_SPLIT_DEPTH
        ):
            raise

        children = _split_polygon_once(geom)
        if not children:
            raise

        print(
            f"[{label}] WAF rejeitou o fragmento; "
            f"dividindo em {len(children)} parte(s) menores."
        )

        by_id: dict[str, dict[str, Any]] = {}

        for child_idx, child in enumerate(children, start=1):
            items = _query_stac_geometry_adaptive(
                session,
                child,
                start_date,
                end_date,
                label=f"{label}.{child_idx}",
                depth=depth + 1,
            )

            for item in items:
                item_id = str(item.get("id") or "")
                if item_id:
                    by_id[item_id] = item

        return list(by_id.values())


def stac_preflight(
    start_date: str,
    end_date: str,
) -> None:
    body = {
        "collections": [STAC_COLLECTION],
        "datetime": stac_datetime_range(start_date, end_date),
        "limit": 1,
        "fields": {"exclude": ["assets"]},
    }

    with requests.Session() as session:
        session.headers.update(
            {
                "Accept": "application/geo+json, application/json",
                "Content-Type": "application/json",
                "User-Agent": "coverage-optimization-cdse-nodes/3.3.3",
            }
        )

        payload = request_json(
            session,
            "POST",
            STAC_SEARCH_URL,
            json_body=body,
            label="STAC preflight",
        )

    features = payload.get("features")
    if not isinstance(features, list):
        raise RuntimeError(
            "STAC preflight respondeu JSON, mas sem lista 'features'."
        )

    print(
        f"[STAC preflight] OK: resposta JSON válida; "
        f"{len(features)} item(ns) na amostra."
    )


def query_stac_exact(
    aoi: AOI,
    start_date: str,
    end_date: str,
) -> list[dict[str, Any]]:
    source_parts = polygon_parts(aoi.geometry)
    chunks: list[Polygon] = []

    for source_part in source_parts:
        chunks.extend(
            _prepare_stac_chunks(
                source_part,
                start_date,
                end_date,
            )
        )

    if not chunks:
        return []

    print(
        f"[STAC] {len(source_parts)} parte(s) da AOI -> "
        f"{len(chunks)} fragmento(s) de consulta; "
        f"alvo <= {STAC_TARGET_REQUEST_BYTES} bytes por POST."
    )

    by_id: dict[str, dict[str, Any]] = {}

    with requests.Session() as session:
        session.headers.update(
            {
                "Accept": "application/geo+json, application/json",
                "Content-Type": "application/json",
                "User-Agent": "coverage-optimization-cdse-nodes/3.3.3",
            }
        )

        for idx, chunk in enumerate(chunks, start=1):
            body_bytes = _stac_body_size_bytes(
                chunk,
                start_date,
                end_date,
            )

            print(
                f"[STAC] fragmento {idx}/{len(chunks)}: "
                f"{body_bytes:,} bytes de request."
            )

            items = _query_stac_geometry_adaptive(
                session,
                chunk,
                start_date,
                end_date,
                label=f"STAC fragmento {idx}/{len(chunks)}",
            )

            for item in items:
                item_id = str(item.get("id") or "")
                if item_id:
                    by_id[item_id] = item

    filtered: list[dict[str, Any]] = []

    for item in by_id.values():
        item_geometry = item.get("geometry")

        if item_geometry:
            try:
                if not shape(item_geometry).intersects(aoi.geometry):
                    continue
            except Exception:
                pass

        filtered.append(item)

    filtered.sort(
        key=lambda item: (
            ((item.get("properties") or {}).get("datetime") or ""),
            str(item.get("id") or ""),
        )
    )

    return filtered

def stac_item_safe_name(item: dict[str, Any]) -> str:
    item_id = str(item.get("id") or "").strip()

    if not item_id:
        raise ValueError("Item STAC sem id.")

    if item_id.upper().endswith(".SAFE"):
        return item_id

    return f"{item_id}.SAFE"


def _chunks(values: list[Any], size: int):
    for idx in range(0, len(values), size):
        yield values[idx:idx + size]


def _filterlist_products(
    session: requests.Session,
    names: list[str],
) -> list[dict[str, Any]]:
    payload = request_json(
        session,
        "POST",
        ODATA_FILTER_LIST_URL,
        json_body={
            "FilterProducts": [{"Name": name} for name in names]
        },
        label="OData FilterList",
    )

    values = payload.get("value")
    if values is None:
        values = payload.get("result")

    if not isinstance(values, list):
        raise RuntimeError(
            "FilterList sem lista em 'value'/'result'."
        )

    return [item for item in values if isinstance(item, dict)]


def _odata_product_by_exact_name(
    session: requests.Session,
    name: str,
) -> dict[str, Any] | None:
    escaped = name.replace("'", "''")

    payload = request_json(
        session,
        "GET",
        CATALOGUE_URL,
        params={
            "$filter": f"Name eq '{escaped}'",
            "$top": 2,
        },
        label=f"OData nome exato",
    )

    values = payload.get("value", [])
    if not isinstance(values, list):
        raise RuntimeError("OData sem lista 'value' na busca por nome.")

    matches = [
        item
        for item in values
        if isinstance(item, dict) and item.get("Name") == name
    ]

    if not matches:
        return None

    if len(matches) > 1:
        raise RuntimeError(
            f"Mais de um produto OData com nome exato {name}."
        )

    return matches[0]


def resolve_stac_to_odata(
    stac_items: list[dict[str, Any]],
    aoi: AOI,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    stac_by_name = {
        stac_item_safe_name(item): item
        for item in stac_items
    }

    names = list(stac_by_name)
    found: dict[str, dict[str, Any]] = {}

    with requests.Session() as session:
        session.headers.update(
            {
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "coverage-optimization-cdse-nodes/3.3.3",
            }
        )

        for batch in _chunks(names, ODATA_FILTERLIST_BATCH):
            try:
                products = _filterlist_products(session, batch)
            except Exception as exc:
                print(
                    "[CATÁLOGO] FilterList falhou para um lote; "
                    f"usando fallback por nome. Motivo: {exc}"
                )
                products = []

            for product in products:
                name = str(product.get("Name") or "")
                if name in stac_by_name:
                    found[name] = product

        missing = [name for name in names if name not in found]

        for idx, name in enumerate(missing, start=1):
            product = _odata_product_by_exact_name(session, name)

            if product is not None:
                found[name] = product

            if idx % 25 == 0 or idx == len(missing):
                print(
                    f"[CATÁLOGO] resolução individual OData: "
                    f"{idx}/{len(missing)}."
                )

    products: list[dict[str, Any]] = []
    issues: list[dict[str, str]] = []

    for name, item in stac_by_name.items():
        product = found.get(name)

        if product is None:
            issues.append(
                {
                    "name": name,
                    "reason": (
                        "Presente no STAC, mas não resolvido no OData "
                        "atual por nome exato."
                    ),
                }
            )
            continue

        product = dict(product)
        product["_catalog_backend"] = "stac-exact"
        product["_stac_id"] = item.get("id")
        product["_stac_geometry"] = item.get("geometry")
        product["_stac_properties"] = item.get("properties") or {}

        # Verificação adicional quando o OData traz GeoFootprint.
        geo = product.get("GeoFootprint")
        if geo:
            try:
                if not shape(geo).intersects(aoi.geometry):
                    issues.append(
                        {
                            "name": name,
                            "reason": (
                                "GeoFootprint OData não intersecta a AOI "
                                "após resolução do item STAC."
                            ),
                        }
                    )
                    continue
            except Exception as exc:
                issues.append(
                    {
                        "name": name,
                        "reason": f"GeoFootprint inválido: {exc}",
                    }
                )
                continue

        products.append(product)

    products.sort(
        key=lambda product: (
            ((product.get("ContentDate") or {}).get("Start") or ""),
            str(product.get("Name") or ""),
        )
    )

    return products, issues


def build_filter(
    wkt_geometry: str,
    start_date: str,
    end_date: str,
) -> str:
    start_dt = parse_date(start_date)
    end_exclusive = parse_date(end_date) + timedelta(days=1)

    if end_exclusive <= start_dt:
        raise ValueError("A data final deve ser igual ou posterior à inicial.")

    return " and ".join(
        [
            f"Collection/Name eq '{COLLECTION}'",
            (
                "Attributes/OData.CSC.StringAttribute/any("
                "att:att/Name eq 'productType' and "
                f"att/OData.CSC.StringAttribute/Value eq '{PRODUCT_TYPE}')"
            ),
            (
                "OData.CSC.Intersects("
                f"area=geography'SRID=4326;{wkt_geometry}')"
            ),
            f"ContentDate/Start ge {iso_odata(start_dt)}",
            f"ContentDate/Start lt {iso_odata(end_exclusive)}",
        ]
    )


def _query_odata_small_geometry(
    geometry_wkt: str,
    start_date: str,
    end_date: str,
    *,
    label: str,
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {
        "$filter": build_filter(
            geometry_wkt,
            start_date,
            end_date,
        ),
        "$top": PAGE_SIZE,
        "$orderby": "ContentDate/Start asc",
        "$count": "true",
    }

    products: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    url: str | None = CATALOGUE_URL
    first = True
    page = 0

    with requests.Session() as session:
        session.headers.update(
            {
                "Accept": "application/json",
                "User-Agent": "coverage-optimization-cdse-nodes/3.3.3",
            }
        )

        while url:
            page += 1

            payload = request_json(
                session,
                "GET",
                url,
                params=params if first else None,
                label=f"{label} página {page}",
            )

            values = payload.get("value", [])
            if not isinstance(values, list):
                raise RuntimeError("OData sem lista 'value'.")

            for product in values:
                if not isinstance(product, dict):
                    continue

                product_id = str(product.get("Id") or "")
                if product_id and product_id not in seen_ids:
                    seen_ids.add(product_id)
                    products.append(product)

            print(
                f"[{label}] página {page}: {len(values)} produtos; "
                f"{len(products)} únicos nesta parte."
            )

            url = payload.get("@odata.nextLink")
            first = False

    return products


def query_odata_bbox_exact_local(
    aoi: AOI,
    start_date: str,
    end_date: str,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    parts = polygon_parts(aoi.geometry)
    candidates: dict[str, dict[str, Any]] = {}

    for idx, part in enumerate(parts, start=1):
        bbox_geometry = box(*part.bounds)

        products = _query_odata_small_geometry(
            bbox_geometry.wkt,
            start_date,
            end_date,
            label=f"OData BBOX parte {idx}/{len(parts)}",
        )

        for product in products:
            product_id = str(product.get("Id") or "")
            if product_id:
                candidates[product_id] = product

    print(
        f"[OData BBOX] {len(candidates)} candidatos únicos "
        "antes do filtro local."
    )

    accepted: list[dict[str, Any]] = []
    issues: list[dict[str, str]] = []

    for product in candidates.values():
        name = str(product.get("Name") or product.get("Id") or "")
        geo = product.get("GeoFootprint")

        if not geo:
            issues.append(
                {
                    "name": name,
                    "reason": (
                        "Fallback BBOX: produto sem GeoFootprint; "
                        "não foi possível validar a interseção real."
                    ),
                }
            )
            continue

        try:
            footprint = shape(geo)
        except Exception as exc:
            issues.append(
                {
                    "name": name,
                    "reason": f"GeoFootprint inválido: {exc}",
                }
            )
            continue

        if footprint.intersects(aoi.geometry):
            product = dict(product)
            product["_catalog_backend"] = "odata-bbox-local-exact"
            accepted.append(product)

    accepted.sort(
        key=lambda product: (
            ((product.get("ContentDate") or {}).get("Start") or ""),
            str(product.get("Name") or ""),
        )
    )

    print(
        f"[OData BBOX] {len(accepted)} produtos após "
        "interseção local com a AOI real."
    )

    return accepted, issues


def query_catalog(
    aoi: AOI,
    start_date: str,
    end_date: str,
    backend: str,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], str]:
    if backend in {"auto", "stac"}:
        try:
            print(
                "[CATÁLOGO] STAC POST com geometria real "
                "(uma consulta por parte poligonal)."
            )

            stac_preflight(
                start_date,
                end_date,
            )

            stac_items = query_stac_exact(
                aoi,
                start_date,
                end_date,
            )

            print(f"[STAC] {len(stac_items)} itens únicos.")

            products, issues = resolve_stac_to_odata(
                stac_items,
                aoi,
            )

            print(
                f"[STAC→OData] {len(products)} produtos com UUID."
            )

            return products, issues, "stac-exact"

        except Exception as exc:
            if backend == "stac":
                raise

            print(
                "[CATÁLOGO] STAC falhou; usando fallback "
                "OData BBOX + interseção local exata."
            )
            print(
                f"[CATÁLOGO] Motivo: {type(exc).__name__}: {exc}"
            )

    products, issues = query_odata_bbox_exact_local(
        aoi,
        start_date,
        end_date,
    )

    return products, issues, "odata-bbox-local-exact"

def attributes_to_dict(product: dict[str, Any]) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    for attr in product.get("Attributes") or []:
        name = attr.get("Name")
        if name:
            attrs[name] = attr.get("Value")
    return attrs


def normalize_product_name(name: str) -> str:
    normalized = Path(name).name.upper()

    if normalized.endswith(".ZIP"):
        normalized = normalized[:-4]
    if normalized.endswith(".SAFE"):
        normalized = normalized[:-5]

    return normalized


def product_catalog_row(product: dict[str, Any]) -> dict[str, Any]:
    attrs = attributes_to_dict(product)
    content_date = product.get("ContentDate") or {}
    stac_props = product.get("_stac_properties") or {}

    return {
        "id": product.get("Id"),
        "name": product.get("Name"),
        "catalog_backend": product.get("_catalog_backend"),
        "start": content_date.get("Start") or stac_props.get("datetime"),
        "end": content_date.get("End"),
        "product_type": attrs.get("productType") or stac_props.get("product:type"),
        "cloud_cover_catalog": (
            attrs.get("cloudCover")
            if attrs.get("cloudCover") is not None
            else stac_props.get("eo:cloud_cover")
        ),
        "tile_id": (
            attrs.get("tileId")
            or attrs.get("tileIdentifier")
            or stac_props.get("grid:code")
        ),
        "content_length_full_product_bytes": product.get("ContentLength"),
        "s3_path": product.get("S3Path"),
    }

class TokenManager:
    def __init__(
        self,
        username: str,
        password: str,
        totp: str | None = None,
    ):
        self.username = username
        self.password = password
        self.totp = totp
        self._access_token: str | None = None
        self._refresh_token: str | None = None
        self._expires_at = 0.0
        self._lock = threading.Lock()

    def _password_token(self) -> dict[str, Any]:
        data = {
            "client_id": "cdse-public",
            "grant_type": "password",
            "username": self.username,
            "password": self.password,
        }

        if self.totp:
            data["totp"] = self.totp

        response = requests.post(
            TOKEN_URL,
            data=data,
            timeout=REQUEST_TIMEOUT,
            verify=certifi.where(),
        )
        response.raise_for_status()
        return response.json()

    def _refresh(self) -> dict[str, Any]:
        if not self._refresh_token:
            return self._password_token()

        response = requests.post(
            TOKEN_URL,
            data={
                "client_id": "cdse-public",
                "grant_type": "refresh_token",
                "refresh_token": self._refresh_token,
            },
            timeout=REQUEST_TIMEOUT,
            verify=certifi.where(),
        )

        if response.status_code >= 400:
            return self._password_token()

        return response.json()

    def get(self, force_refresh: bool = False) -> str:
        with self._lock:
            now = time.time()

            if (
                not force_refresh
                and self._access_token
                and now < self._expires_at - 30
            ):
                return self._access_token

            payload = (
                self._refresh()
                if self._refresh_token
                else self._password_token()
            )

            self._access_token = payload["access_token"]
            self._refresh_token = payload.get(
                "refresh_token",
                self._refresh_token,
            )
            self._expires_at = now + int(payload.get("expires_in", 300))

            return self._access_token


def node_children_uri(node: dict[str, Any]) -> str | None:
    nodes = node.get("Nodes")
    if isinstance(nodes, dict):
        uri = nodes.get("uri")
        if uri:
            return str(uri)
    return None


def node_children_number(node: dict[str, Any]) -> int:
    try:
        return int(node.get("ChildrenNumber") or 0)
    except (TypeError, ValueError):
        return 0


def node_content_length(node: dict[str, Any]) -> int | None:
    try:
        value = int(node.get("ContentLength"))
        return value if value >= 0 else None
    except (TypeError, ValueError):
        return None


def list_nodes(
    session: requests.Session,
    url: str,
    *,
    label: str,
) -> list[dict[str, Any]]:
    payload = request_json_with_retry(
        session,
        url,
        label=label,
    )

    values = payload.get("result")
    if values is None:
        values = payload.get("value")

    if not isinstance(values, list):
        raise RuntimeError(
            f"[{label}] resposta de Nodes sem lista em 'result'/'value'."
        )

    return values


def odata_node_component(name: str) -> str:
    return quote(name, safe="._-")


def node_value_url(parent_listing_url: str, node_name: str) -> str:
    return (
        f"{parent_listing_url}"
        f"({odata_node_component(node_name)})/$value"
    )


def select_folder(
    nodes: list[dict[str, Any]],
    folder_name: str,
) -> dict[str, Any] | None:
    for node in nodes:
        if (
            str(node.get("Name", "")).upper() == folder_name.upper()
            and node_children_number(node) > 0
        ):
            return node
    return None


def files_matching_suffix(
    nodes: list[dict[str, Any]],
    suffix: str,
) -> list[dict[str, Any]]:
    suffix_upper = suffix.upper()

    return [
        node
        for node in nodes
        if str(node.get("Name", "")).upper().endswith(suffix_upper)
        and node_children_number(node) == 0
    ]


def make_node_file(
    *,
    product_id: str,
    product_name: str,
    suffix: str,
    parent_listing_url: str,
    relative_parent: str,
    node: dict[str, Any],
) -> NodeFile:
    node_name = str(node["Name"])
    relative_path = str(
        Path(relative_parent) / node_name
    ).replace("\\", "/")

    return NodeFile(
        product_id=product_id,
        product_name=product_name,
        suffix=suffix,
        node_name=node_name,
        relative_path=relative_path,
        value_url=node_value_url(parent_listing_url, node_name),
        content_length=node_content_length(node),
    )


def discover_required_nodes_specific(
    session: requests.Session,
    product: dict[str, Any],
) -> list[NodeFile]:
    product_id = str(product["Id"])
    product_name = str(product["Name"])

    root_listing_url = (
        f"{DOWNLOAD_BASE}/Products({product_id})/Nodes"
    )

    root_nodes = list_nodes(
        session,
        root_listing_url,
        label=f"NODES {product_name} ROOT",
    )

    product_root: dict[str, Any] | None = None

    for node in root_nodes:
        if str(node.get("Name", "")) == product_name:
            product_root = node
            break

    if product_root is None:
        root_folders = [
            node
            for node in root_nodes
            if node_children_number(node) > 0
        ]

        if len(root_folders) == 1:
            product_root = root_folders[0]
        else:
            raise RuntimeError(
                "Não foi possível identificar univocamente a raiz .SAFE."
            )

    safe_name = str(product_root["Name"])
    safe_listing_url = node_children_uri(product_root)

    if not safe_listing_url:
        raise RuntimeError("Raiz SAFE sem URI de filhos.")

    safe_children = list_nodes(
        session,
        safe_listing_url,
        label=f"NODES {product_name} SAFE",
    )

    result: list[NodeFile] = []

    mtd_matches = files_matching_suffix(
        safe_children,
        "MTD_MSIL2A.xml",
    )
    if len(mtd_matches) != 1:
        raise RuntimeError(
            f"Esperado 1 MTD_MSIL2A.xml; encontrados {len(mtd_matches)}."
        )

    result.append(
        make_node_file(
            product_id=product_id,
            product_name=product_name,
            suffix="MTD_MSIL2A.xml",
            parent_listing_url=safe_listing_url,
            relative_parent=safe_name,
            node=mtd_matches[0],
        )
    )

    granule_folder = select_folder(safe_children, "GRANULE")
    if granule_folder is None:
        raise RuntimeError("Pasta GRANULE não encontrada.")

    granule_listing_url = node_children_uri(granule_folder)
    if not granule_listing_url:
        raise RuntimeError("Pasta GRANULE sem URI de filhos.")

    granules = list_nodes(
        session,
        granule_listing_url,
        label=f"NODES {product_name} GRANULE",
    )

    granule_dirs = [
        node for node in granules if node_children_number(node) > 0
    ]

    if len(granule_dirs) != 1:
        raise RuntimeError(
            "Esperado exatamente 1 granule no produto tile L2A; "
            f"encontrados {len(granule_dirs)}."
        )

    granule = granule_dirs[0]
    granule_name = str(granule["Name"])
    granule_children_url = node_children_uri(granule)

    if not granule_children_url:
        raise RuntimeError("Granule sem URI de filhos.")

    granule_children = list_nodes(
        session,
        granule_children_url,
        label=f"NODES {product_name} {granule_name}",
    )

    qi_folder = select_folder(granule_children, "QI_DATA")
    if qi_folder is None:
        raise RuntimeError("Pasta QI_DATA não encontrada.")

    qi_url = node_children_uri(qi_folder)
    if not qi_url:
        raise RuntimeError("QI_DATA sem URI de filhos.")

    qi_children = list_nodes(
        session,
        qi_url,
        label=f"NODES {product_name} QI_DATA",
    )

    cloud_matches = files_matching_suffix(
        qi_children,
        "MSK_CLDPRB_20m.jp2",
    )

    if len(cloud_matches) != 1:
        raise RuntimeError(
            "Esperado 1 MSK_CLDPRB_20m.jp2; "
            f"encontrados {len(cloud_matches)}."
        )

    result.append(
        make_node_file(
            product_id=product_id,
            product_name=product_name,
            suffix="MSK_CLDPRB_20m.jp2",
            parent_listing_url=qi_url,
            relative_parent=(
                f"{safe_name}/GRANULE/{granule_name}/QI_DATA"
            ),
            node=cloud_matches[0],
        )
    )

    img_folder = select_folder(granule_children, "IMG_DATA")
    if img_folder is None:
        raise RuntimeError("Pasta IMG_DATA não encontrada.")

    img_url = node_children_uri(img_folder)
    if not img_url:
        raise RuntimeError("IMG_DATA sem URI de filhos.")

    img_children = list_nodes(
        session,
        img_url,
        label=f"NODES {product_name} IMG_DATA",
    )

    r10_folder = select_folder(img_children, "R10m")
    if r10_folder is None:
        raise RuntimeError("Pasta IMG_DATA/R10m não encontrada.")

    r10_url = node_children_uri(r10_folder)
    if not r10_url:
        raise RuntimeError("R10m sem URI de filhos.")

    r10_children = list_nodes(
        session,
        r10_url,
        label=f"NODES {product_name} R10m",
    )

    tci_matches = files_matching_suffix(
        r10_children,
        "TCI_10m.jp2",
    )

    if len(tci_matches) != 1:
        raise RuntimeError(
            f"Esperado 1 *_TCI_10m.jp2; encontrados {len(tci_matches)}."
        )

    result.append(
        make_node_file(
            product_id=product_id,
            product_name=product_name,
            suffix="TCI_10m.jp2",
            parent_listing_url=r10_url,
            relative_parent=(
                f"{safe_name}/GRANULE/{granule_name}/IMG_DATA/R10m"
            ),
            node=tci_matches[0],
        )
    )

    return result


def folder_priority(relative_path: str) -> tuple[int, int, str]:
    parts = [
        part.upper()
        for part in relative_path.replace("\\", "/").split("/")
        if part
    ]

    priority = 99
    for part in parts:
        if part in PRIORITY_DIR_NAMES:
            priority = min(priority, PRIORITY_DIR_NAMES[part])

    return (priority, len(parts), relative_path)


def discover_required_nodes_recursive(
    session: requests.Session,
    product: dict[str, Any],
) -> list[NodeFile]:
    product_id = str(product["Id"])
    product_name = str(product["Name"])

    root_url = f"{DOWNLOAD_BASE}/Products({product_id})/Nodes"
    root_nodes = list_nodes(
        session,
        root_url,
        label=f"NODES-FALLBACK {product_name} ROOT",
    )

    roots = [
        node for node in root_nodes if node_children_number(node) > 0
    ]

    if not roots:
        raise RuntimeError("Fallback: nenhum diretório raiz encontrado.")

    queue: list[tuple[str, str]] = []

    for root in roots:
        uri = node_children_uri(root)
        if uri:
            queue.append((str(root["Name"]), uri))

    found: dict[str, list[NodeFile]] = {
        suffix: [] for suffix in REQUIRED_SUFFIXES
    }

    visited_urls: set[str] = set()

    while queue:
        queue.sort(key=lambda item: folder_priority(item[0]))
        relative_parent, listing_url = queue.pop(0)

        if listing_url in visited_urls:
            continue
        visited_urls.add(listing_url)

        children = list_nodes(
            session,
            listing_url,
            label=f"NODES-FALLBACK {product_name}",
        )

        for node in children:
            node_name = str(node.get("Name", ""))
            children_count = node_children_number(node)

            if children_count > 0:
                child_uri = node_children_uri(node)
                if child_uri:
                    queue.append(
                        (
                            f"{relative_parent}/{node_name}",
                            child_uri,
                        )
                    )
                continue

            for suffix in REQUIRED_SUFFIXES:
                if node_name.upper().endswith(suffix.upper()):
                    found[suffix].append(
                        make_node_file(
                            product_id=product_id,
                            product_name=product_name,
                            suffix=suffix,
                            parent_listing_url=listing_url,
                            relative_parent=relative_parent,
                            node=node,
                        )
                    )

    result: list[NodeFile] = []

    for suffix in REQUIRED_SUFFIXES:
        matches = found[suffix]
        if len(matches) != 1:
            raise RuntimeError(
                f"Fallback: esperado 1 arquivo para '{suffix}', "
                f"encontrados {len(matches)}."
            )
        result.append(matches[0])

    return result


def discover_required_nodes(
    session: requests.Session,
    product: dict[str, Any],
) -> list[NodeFile]:
    try:
        return discover_required_nodes_specific(session, product)
    except Exception as specific_error:
        print(
            f"[{product.get('Name')}] navegação dirigida falhou: "
            f"{specific_error}"
        )
        print(
            f"[{product.get('Name')}] tentando fallback recursivo..."
        )

        try:
            return discover_required_nodes_recursive(session, product)
        except Exception as recursive_error:
            raise RuntimeError(
                "Falha dirigida e no fallback. "
                f"Dirigida: {specific_error} | "
                f"Fallback: {recursive_error}"
            ) from recursive_error


def zip_required_members(
    zip_path: Path,
) -> dict[str, list[zipfile.ZipInfo]]:
    matches = {suffix: [] for suffix in REQUIRED_SUFFIXES}

    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            for info in archive.infolist():
                upper = info.filename.upper()

                for suffix in REQUIRED_SUFFIXES:
                    if upper.endswith(suffix.upper()):
                        matches[suffix].append(info)
    except (OSError, zipfile.BadZipFile):
        return {suffix: [] for suffix in REQUIRED_SUFFIXES}

    return matches


def valid_compatible_zip(zip_path: Path) -> bool:
    if not zip_path.is_file():
        return False

    matches = zip_required_members(zip_path)

    return all(
        len(matches[suffix]) == 1
        and matches[suffix][0].file_size > 0
        for suffix in REQUIRED_SUFFIXES
    )


def find_suffix_files(
    product_dir: Path,
) -> dict[str, list[Path]]:
    result = {suffix: [] for suffix in REQUIRED_SUFFIXES}

    if not product_dir.is_dir():
        return result

    for path in product_dir.rglob("*"):
        if not path.is_file() or path.name.endswith(".part"):
            continue

        upper = path.name.upper()
        for suffix in REQUIRED_SUFFIXES:
            if upper.endswith(suffix.upper()):
                result[suffix].append(path)

    return result


def valid_nodes_tree(product_dir: Path) -> bool:
    matches = find_suffix_files(product_dir)

    return all(
        len(matches[suffix]) == 1
        and matches[suffix][0].stat().st_size > 0
        for suffix in REQUIRED_SUFFIXES
    )


def output_paths(
    download_dir: Path,
    product_name: str,
) -> tuple[Path, Path]:
    return (
        download_dir / product_name,
        download_dir / f"{product_name}.zip",
    )


def product_is_complete(
    download_dir: Path,
    product_name: str,
    output_mode: str,
) -> bool:
    product_dir, zip_path = output_paths(download_dir, product_name)

    if output_mode == "mini-zip":
        return valid_compatible_zip(zip_path)

    if output_mode == "nodes":
        return valid_nodes_tree(product_dir)

    return valid_compatible_zip(zip_path) and valid_nodes_tree(product_dir)


def build_mini_zip(
    source_root: Path,
    nodes: list[NodeFile],
    zip_path: Path,
) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    part_zip = zip_path.with_suffix(zip_path.suffix + ".part")

    if part_zip.exists():
        part_zip.unlink()

    with zipfile.ZipFile(
        part_zip,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        allowZip64=True,
    ) as archive:
        for node in nodes:
            source = source_root / Path(node.relative_path)

            if not source.is_file():
                raise FileNotFoundError(
                    f"Node baixado não encontrado: {source}"
                )

            archive.write(
                source,
                arcname=node.relative_path.replace("\\", "/"),
            )

    if not valid_compatible_zip(part_zip):
        part_zip.unlink(missing_ok=True)
        raise RuntimeError(
            "Mini ZIP criado, mas a validação dos três artefatos falhou."
        )

    part_zip.replace(zip_path)


def download_node_file(
    node: NodeFile,
    destination: Path,
    token_manager: TokenManager,
) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    part_path = destination.with_name(destination.name + ".part")

    expected_size = node.content_length

    if destination.exists():
        actual = destination.stat().st_size
        if actual > 0 and (
            expected_size is None or actual == expected_size
        ):
            return "JA_EXISTIA"
        destination.unlink()

    if part_path.exists() and expected_size is not None:
        part_size = part_path.stat().st_size
        if part_size == expected_size and part_size > 0:
            part_path.replace(destination)
            return "PART_COMPLETO"
        if part_size > expected_size:
            part_path.unlink()

    force_refresh = False
    last_error: Exception | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        response: requests.Response | None = None

        try:
            current_size = (
                part_path.stat().st_size
                if part_path.exists()
                else 0
            )

            headers = {
                "Authorization": (
                    f"Bearer "
                    f"{token_manager.get(force_refresh=force_refresh)}"
                ),
                "User-Agent": "coverage-optimization-cdse-nodes/3.3",
            }
            force_refresh = False

            if current_size:
                headers["Range"] = f"bytes={current_size}-"

            response = requests.get(
                node.value_url,
                headers=headers,
                stream=True,
                timeout=REQUEST_TIMEOUT,
                verify=certifi.where(),
                allow_redirects=True,
            )

            if response.status_code == 401:
                response.close()
                force_refresh = True

                if attempt == MAX_ATTEMPTS:
                    raise RuntimeError(
                        f"401 persistente para {node.relative_path}"
                    )

                print(
                    f"[NODE] 401 em {node.node_name}; renovando token."
                )
                continue

            if response.status_code == 416 and part_path.exists():
                response.close()

                if (
                    expected_size is not None
                    and part_path.stat().st_size == expected_size
                ):
                    part_path.replace(destination)
                    return "PART_COMPLETO"

                part_path.unlink()
                continue

            if response.status_code in RETRYABLE_HTTP_STATUS:
                if attempt == MAX_ATTEMPTS:
                    response.raise_for_status()

                delay = retry_delay(attempt, response)
                print(
                    f"[NODE] {node.node_name}: "
                    f"HTTP {response.status_code}; "
                    f"repetindo em {delay:.1f}s."
                )
                response.close()
                time.sleep(delay)
                continue

            response.raise_for_status()

            append = current_size > 0 and response.status_code == 206
            mode = "ab" if append else "wb"

            if current_size > 0 and not append:
                current_size = 0

            response_length_header = response.headers.get("Content-Length")
            response_length = (
                int(response_length_header)
                if response_length_header
                else None
            )

            response_total = (
                current_size + response_length
                if response_length is not None
                else None
            )

            with open(part_path, mode) as handle:
                for chunk in response.iter_content(
                    chunk_size=DOWNLOAD_CHUNK_SIZE
                ):
                    if chunk:
                        handle.write(chunk)

            response.close()
            actual_size = part_path.stat().st_size

            if actual_size <= 0:
                raise IOError("arquivo Node baixado com tamanho zero")

            if (
                expected_size is not None
                and actual_size != expected_size
            ):
                raise IOError(
                    f"tamanho {actual_size}; esperado {expected_size}"
                )

            if (
                expected_size is None
                and response_total is not None
                and actual_size != response_total
            ):
                raise IOError(
                    f"tamanho {actual_size}; esperado {response_total}"
                )

            part_path.replace(destination)
            return "BAIXADO"

        except (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.ChunkedEncodingError,
            IOError,
        ) as exc:
            last_error = exc

            if response is not None:
                response.close()

            if attempt == MAX_ATTEMPTS:
                break

            delay = retry_delay(attempt, response)
            print(
                f"[NODE] {node.node_name}: "
                f"{type(exc).__name__}: {exc}; "
                f"tentativa {attempt}/{MAX_ATTEMPTS}; "
                f"retomando em {delay:.1f}s."
            )
            time.sleep(delay)

        except requests.exceptions.RequestException:
            if response is not None:
                response.close()
            raise

    raise RuntimeError(
        f"Falha ao baixar {node.relative_path} "
        f"após {MAX_ATTEMPTS} tentativas."
    ) from last_error


def process_product(
    product: dict[str, Any],
    download_dir: Path,
    output_mode: str,
    token_manager: TokenManager | None,
    *,
    inspect_only: bool,
    force: bool,
) -> ProductResult:
    product_id = str(product["Id"])
    product_name = str(product["Name"])

    if (
        not inspect_only
        and not force
        and product_is_complete(
            download_dir,
            product_name,
            output_mode,
        )
    ):
        return ProductResult(
            product_id=product_id,
            product_name=product_name,
            status="JA_PRONTO",
            message="Saída local já contém os três artefatos.",
            output_path=str(download_dir),
            nodes=[],
        )

    with requests.Session() as session:
        session.headers.update(
            {
                "Accept": "application/json",
                "User-Agent": "coverage-optimization-cdse-nodes/3.3",
            }
        )
        nodes = discover_required_nodes(session, product)

    if inspect_only:
        return ProductResult(
            product_id=product_id,
            product_name=product_name,
            status="NODES_RESOLVIDOS",
            message="Os três Nodes foram localizados; nenhum download feito.",
            output_path=None,
            nodes=nodes,
        )

    if token_manager is None:
        raise RuntimeError("TokenManager ausente.")

    product_dir, zip_path = output_paths(
        download_dir,
        product_name,
    )

    if output_mode == "mini-zip":
        source_root = (
            download_dir
            / "_nodes_tmp"
            / normalize_product_name(product_name)
        )
    else:
        source_root = download_dir

    if force:
        if output_mode in {"mini-zip", "both"}:
            zip_path.unlink(missing_ok=True)

        if output_mode in {"nodes", "both"} and product_dir.exists():
            shutil.rmtree(product_dir)

        if output_mode == "mini-zip" and source_root.exists():
            shutil.rmtree(source_root)

    for node in nodes:
        destination = source_root / Path(node.relative_path)

        status = download_node_file(
            node=node,
            destination=destination,
            token_manager=token_manager,
        )

        print(
            f"[{product_name}] {node.suffix}: {status}"
        )

    for node in nodes:
        local_path = source_root / Path(node.relative_path)

        if not local_path.is_file():
            raise RuntimeError(
                f"Arquivo esperado não existe: {local_path}"
            )

        if local_path.stat().st_size <= 0:
            raise RuntimeError(f"Arquivo vazio: {local_path}")

        if (
            node.content_length is not None
            and local_path.stat().st_size != node.content_length
        ):
            raise RuntimeError(
                f"Tamanho divergente em {local_path}: "
                f"{local_path.stat().st_size} != "
                f"{node.content_length}"
            )

    if output_mode in {"mini-zip", "both"}:
        build_mini_zip(
            source_root=source_root,
            nodes=nodes,
            zip_path=zip_path,
        )

    if output_mode == "mini-zip":
        shutil.rmtree(source_root, ignore_errors=True)

        tmp_parent = download_dir / "_nodes_tmp"
        try:
            tmp_parent.rmdir()
        except OSError:
            pass

        output = str(zip_path)

    elif output_mode == "nodes":
        if not valid_nodes_tree(product_dir):
            raise RuntimeError(
                "Árvore mínima SAFE criada, mas validação final falhou."
            )
        output = str(product_dir)

    else:
        if not valid_nodes_tree(product_dir):
            raise RuntimeError(
                "Árvore mínima SAFE criada, mas validação final falhou."
            )
        if not valid_compatible_zip(zip_path):
            raise RuntimeError(
                "Mini ZIP criado, mas validação final falhou."
            )
        output = f"{product_dir} | {zip_path}"

    return ProductResult(
        product_id=product_id,
        product_name=product_name,
        status="PRONTO",
        message="Três artefatos requeridos baixados e validados.",
        output_path=output,
        nodes=nodes,
    )


def node_report_rows(
    result: ProductResult,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for node in result.nodes:
        rows.append(
            {
                "product_id": result.product_id,
                "product_name": result.product_name,
                "product_status": result.status,
                "required_suffix": node.suffix,
                "node_name": node.node_name,
                "relative_path": node.relative_path,
                "content_length_bytes": node.content_length,
                "node_value_url": node.value_url,
                "output_path": result.output_path,
            }
        )

    return rows


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("", encoding="utf-8")
        return

    pd.DataFrame(rows).to_csv(path, index=False)


def _study_candidates_for_root(
    apa_input_root: Path,
) -> dict[str, tuple[Path, ...]]:
    recapture = apa_input_root / "recapture"

    return {
        "AL": (
            recapture / "AL" / "multi-polygon-reproj.shp",
        ),
        "BA": (
            recapture / "BA" / "ucs_bahia_31984.shp",
        ),
        "MT": (
            recapture / "MT" / "ucs_pantanal_mt_31981.shp",
            recapture / "MT" / "ucs_pantanal_mg_31981.shp",
            recapture / "MG" / "ucs_pantanal_mg_31981.shp",
        ),
        "MG-SP-RJ": (
            recapture / "MG-SP-RJ" / "APA_Mantiqueira_mgrjsp_31983.shp",
        ),
        "PI-PE-CE": (
            recapture / "PI-PE-CE" / "ucs_pe-pi-ce_31984.shp",
        ),
        "RS": (
            recapture / "RS" / "ibirapuita_31982.shp",
        ),
    }


def resolve_study_aoi(
    area: str,
    *,
    apa_input_root: Path,
) -> Path:
    """
    Resolve deterministicamente a geometria da região.

    Para MT, aceita o caminho legado em recapture/MG apenas porque esse foi
    o nome histórico incorreto do diretório/arquivo. A região lógica e a saída
    continuam sendo MT.
    """
    normalized = area.strip().upper()
    candidates = _study_candidates_for_root(apa_input_root)

    if normalized not in candidates:
        raise KeyError(
            f"Região desconhecida: {area!r}. "
            f"Disponíveis: {', '.join(DEFAULT_STUDY_AREAS)}"
        )

    existing = [
        candidate
        for candidate in candidates[normalized]
        if candidate.is_file()
    ]

    if len(existing) == 1:
        return existing[0]

    if len(existing) > 1:
        # Ordem dos candidatos é preferência explícita:
        # MT correto primeiro; legado MG por último.
        selected = existing[0]
        print(
            f"[PATH] {normalized}: mais de um candidato existe; "
            f"usando preferencialmente {selected}"
        )
        return selected

    tried = "\n  - ".join(
        str(candidate) for candidate in candidates[normalized]
    )

    raise FileNotFoundError(
        f"Nenhuma geometria encontrada para {normalized}. "
        f"Caminhos testados:\n  - {tried}"
    )


def sanitize_area_name(value: str) -> str:
    cleaned = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        value,
    ).strip("._-")

    return cleaned or "AOI"


def resolve_batch_aois(
    args: argparse.Namespace,
) -> list[tuple[str, Path]]:
    apa_input_root = Path(args.apa_input_root)

    requested_areas = (
        [area.upper() for area in args.areas]
        if args.areas
        else list(DEFAULT_STUDY_AREAS)
    )

    resolved: list[tuple[str, Path]] = []
    seen_keys: set[str] = set()

    for area in requested_areas:
        path = resolve_study_aoi(
            area,
            apa_input_root=apa_input_root,
        )

        key = f"{area}|{path.resolve(strict=False)}".lower()

        if key not in seen_keys:
            seen_keys.add(key)
            resolved.append((area, path))

    for custom_geometry in args.geometry or []:
        path = Path(custom_geometry)

        if not path.is_file():
            raise FileNotFoundError(
                f"Geometria customizada não encontrada: {path}"
            )

        base_name = sanitize_area_name(path.stem)
        digest = hashlib.sha1(
            str(path.resolve()).encode("utf-8")
        ).hexdigest()[:8]
        area = f"CUSTOM_{base_name}_{digest}"

        key = f"{area}|{path.resolve()}".lower()

        if key not in seen_keys:
            seen_keys.add(key)
            resolved.append((area, path))

    return resolved


def link_or_copy_file(
    source: Path,
    destination: Path,
    *,
    force: bool,
) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        if not force and valid_compatible_zip(destination):
            return "JA_EXISTIA"

        destination.unlink()

    try:
        os.link(source, destination)
        return "HARDLINK"
    except OSError:
        shutil.copy2(source, destination)
        return "COPIA"


def materialize_cached_zip(
    cache_dir: Path,
    area_products_dir: Path,
    product_name: str,
    *,
    force: bool,
) -> tuple[Path, str]:
    source = cache_dir / f"{product_name}.zip"

    if not valid_compatible_zip(source):
        raise RuntimeError(
            f"Mini-ZIP inválido no cache: {source}"
        )

    destination = area_products_dir / source.name

    mode = link_or_copy_file(
        source,
        destination,
        force=force,
    )

    if not valid_compatible_zip(destination):
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            f"Falha ao validar produto materializado: {destination}"
        )

    return destination, mode


def process_area_batch(
    args: argparse.Namespace,
    *,
    area: str,
    geometry_path: Path,
    download_root: Path,
    token_manager: TokenManager | None,
    shared_cache_dir: Path | None,
) -> dict[str, Any]:
    area_root = download_root / area
    products_dir = area_root / "products"
    reports_dir = area_root / "reports"

    products_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = reports_dir / Path(args.report).name

    print()
    print("=" * 96)
    print(f"[AOI] {area}")
    print(f"[PATH] {geometry_path}")
    print("=" * 96)

    aoi = load_aoi(geometry_path)

    print(
        f"AOI carregada: {aoi.feature_count} feição(ões); "
        f"{aoi.polygon_part_count} parte(s) poligonal(is); "
        f"{aoi.geometry.geom_type}; CRS origem {aoi.source_crs}."
    )

    products, catalog_issues, backend_used = query_catalog(
        aoi,
        args.start,
        args.end,
        args.catalog_backend,
    )

    by_id: dict[str, dict[str, Any]] = {}

    for product in products:
        product_id = str(product.get("Id") or "")

        if product_id:
            by_id[product_id] = product

    products = list(by_id.values())
    products.sort(
        key=lambda product: (
            ((product.get("ContentDate") or {}).get("Start") or ""),
            str(product.get("Name") or ""),
        )
    )

    catalog_total = len(products)

    if args.max_products > 0:
        products = products[:args.max_products]

    print(
        f"[CATÁLOGO] {area}: {catalog_total} produto(s) únicos; "
        f"{len(products)} selecionado(s) para esta execução."
    )

    catalog_rows = [
        product_catalog_row(product)
        for product in products
    ]

    if catalog_issues:
        issues_path = reports_dir / (
            f"{report_path.stem}_catalogo_pendencias.csv"
        )
        write_csv(issues_path, catalog_issues)

    if args.catalog_only:
        for row in catalog_rows:
            row["status"] = "CATALOGO"

        write_csv(report_path, catalog_rows)

        return {
            "area": area,
            "geometry": str(geometry_path),
            "status": "OK_CATALOGO",
            "backend": backend_used,
            "catalog_total": catalog_total,
            "processed_products": len(products),
            "ready_products": 0,
            "product_failures": 0,
            "catalog_issues": len(catalog_issues),
            "report": str(report_path),
        }

    use_shared_cache = (
        shared_cache_dir is not None
        and args.output_mode == "mini-zip"
        and not args.inspect_nodes
    )

    processing_dir = (
        shared_cache_dir
        if use_shared_cache
        else products_dir
    )

    result_by_id: dict[str, ProductResult] = {}
    failures: list[dict[str, str]] = []
    all_node_rows: list[dict[str, Any]] = []

    with ThreadPoolExecutor(
        max_workers=max(1, args.workers)
    ) as executor:
        futures = {
            executor.submit(
                process_product,
                product,
                processing_dir,
                args.output_mode,
                token_manager,
                inspect_only=args.inspect_nodes,
                force=args.force,
            ): product
            for product in products
        }

        for future in as_completed(futures):
            product = futures[future]
            product_id = str(product["Id"])
            product_name = str(product["Name"])

            try:
                result = future.result()

                if use_shared_cache and result.status in {
                    "PRONTO",
                    "JA_PRONTO",
                }:
                    local_path, materialization = (
                        materialize_cached_zip(
                            processing_dir,
                            products_dir,
                            product_name,
                            force=args.force,
                        )
                    )

                    result.output_path = str(local_path)
                    result.message = (
                        f"{result.message} "
                        f"AOI={materialization}."
                    )

                result_by_id[product_id] = result
                all_node_rows.extend(node_report_rows(result))

                print(
                    f"[OK][{area}] {product_name}: {result.status}"
                )

            except Exception as exc:
                failures.append(
                    {
                        "area": area,
                        "id": product_id,
                        "name": product_name,
                        "erro": str(exc),
                    }
                )

                result_by_id[product_id] = ProductResult(
                    product_id=product_id,
                    product_name=product_name,
                    status="ERRO",
                    message=str(exc),
                    output_path=None,
                    nodes=[],
                )

                print(
                    f"[ERRO][{area}] {product_name}: {exc}"
                )

    final_rows: list[dict[str, Any]] = []

    for product, catalog_row in zip(products, catalog_rows):
        product_id = str(product["Id"])
        result = result_by_id.get(product_id)
        row = dict(catalog_row)

        if result is None:
            row.update(
                {
                    "status": "SEM_RESULTADO",
                    "message": "",
                    "output_path": "",
                }
            )
        else:
            row.update(
                {
                    "status": result.status,
                    "message": result.message,
                    "output_path": result.output_path or "",
                }
            )

        final_rows.append(row)

    final_rows.sort(
        key=lambda row: (
            row.get("start") or "",
            row.get("name") or "",
        )
    )

    write_csv(report_path, final_rows)

    details_path = reports_dir / (
        f"{report_path.stem}_detalhes.csv"
    )
    write_csv(details_path, all_node_rows)

    if failures:
        failures_path = reports_dir / (
            f"{report_path.stem}_falhas.csv"
        )
        write_csv(failures_path, failures)

    ready = sum(
        1
        for result in result_by_id.values()
        if result.status in {
            "PRONTO",
            "JA_PRONTO",
            "NODES_RESOLVIDOS",
        }
    )

    print(
        f"[FIM][{area}] prontos/resolvidos={ready}/{len(products)}; "
        f"falhas={len(failures)}."
    )

    return {
        "area": area,
        "geometry": str(geometry_path),
        "status": (
            "OK"
            if not failures
            else "OK_COM_FALHAS_DE_PRODUTO"
        ),
        "backend": backend_used,
        "catalog_total": catalog_total,
        "processed_products": len(products),
        "ready_products": ready,
        "product_failures": len(failures),
        "catalog_issues": len(catalog_issues),
        "report": str(report_path),
    }


def main() -> None:
    args = parse_args()
    load_environment()

    aois = resolve_batch_aois(args)

    download_root = Path(args.download_dir)
    download_root.mkdir(parents=True, exist_ok=True)

    print(
        f"Execução massiva NÃO INTERATIVA: {len(aois)} AOI(s)."
    )
    print(
        "Regiões: "
        + ", ".join(area for area, _ in aois)
    )
    print(
        f"Janela: {args.start} a {args.end}; "
        f"output: {download_root.resolve()}"
    )

    for area, path in aois:
        print(f"[PATH] {area} -> {path}")

    token_manager: TokenManager | None = None

    if not args.catalog_only and not args.inspect_nodes:
        username = (
            os.getenv("CDSE_USER")
            or os.getenv("CDSE_USERNAME")
        )
        password = os.getenv("CDSE_PASSWORD")
        totp = os.getenv("CDSE_TOTP")

        if not username or not password:
            raise RuntimeError(
                "Credenciais ausentes. Defina CDSE_USER "
                "(ou CDSE_USERNAME) e CDSE_PASSWORD."
            )

        token_manager = TokenManager(
            username,
            password,
            totp,
        )

    shared_cache_dir: Path | None = None

    if (
        not args.no_shared_cache
        and args.output_mode == "mini-zip"
        and not args.catalog_only
        and not args.inspect_nodes
    ):
        shared_cache_dir = download_root / "_product_cache"
        shared_cache_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        print(
            f"Cache compartilhado: {shared_cache_dir.resolve()}"
        )

    summaries: list[dict[str, Any]] = []

    for index, (area, geometry_path) in enumerate(
        aois,
        start=1,
    ):
        print()
        print(
            f"[BATCH] AOI {index}/{len(aois)}: {area}"
        )

        try:
            summary = process_area_batch(
                args,
                area=area,
                geometry_path=geometry_path,
                download_root=download_root,
                token_manager=token_manager,
                shared_cache_dir=shared_cache_dir,
            )

        except Exception as exc:
            summary = {
                "area": area,
                "geometry": str(geometry_path),
                "status": "ERRO_AOI",
                "backend": "",
                "catalog_total": 0,
                "processed_products": 0,
                "ready_products": 0,
                "product_failures": 0,
                "catalog_issues": 0,
                "report": "",
                "error": f"{type(exc).__name__}: {exc}",
            }

            print(
                f"[ERRO_AOI][{area}] "
                f"{type(exc).__name__}: {exc}"
            )

            if args.fail_fast:
                summaries.append(summary)
                break

        summaries.append(summary)

        summary_path = (
            download_root / args.batch_summary
        )
        write_csv(summary_path, summaries)

    summary_path = download_root / args.batch_summary
    write_csv(summary_path, summaries)

    ok_areas = sum(
        1
        for item in summaries
        if not str(item.get("status", "")).startswith("ERRO")
    )

    failed_areas = len(summaries) - ok_areas

    total_catalog = sum(
        int(item.get("catalog_total") or 0)
        for item in summaries
    )
    total_ready = sum(
        int(item.get("ready_products") or 0)
        for item in summaries
    )
    total_product_failures = sum(
        int(item.get("product_failures") or 0)
        for item in summaries
    )

    print()
    print("=" * 96)
    print("RESUMO DO BATCH")
    print("=" * 96)
    print(f"AOIs concluídas: {ok_areas}/{len(summaries)}")
    print(f"AOIs com erro fatal: {failed_areas}")
    print(f"Produtos no catálogo (soma por AOI): {total_catalog}")
    print(f"Produtos prontos/resolvidos: {total_ready}")
    print(f"Falhas individuais de produto: {total_product_failures}")
    print(f"Resumo: {summary_path.resolve()}")

    if failed_areas:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
