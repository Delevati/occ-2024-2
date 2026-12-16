#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Auditoria visual das máscaras de nuvem utilizadas pela heurística.

O script:
1. Lê o preprocessed_catalog.json já gerado pela heurística;
2. Seleciona cenas representativas ao longo da distribuição de cloud_coverage;
3. Abre os ZIPs já baixados;
4. Extrai:
      - composição colorida (TCI);
      - máscara de nuvens;
5. Recorta ambos pela mesma Área de Interesse;
6. Gera:
      - imagem colorida;
      - máscara;
      - sobreposição;
      - painel comparativo;
7. Cria CSV mostrando a porcentagem de pixels acima de diferentes limiares.

NÃO modifica nenhum arquivo da heurística ou do CPLEX.

Execução padrão:
    python audit_cloud_masks.py

Somente AL:
    python audit_cloud_masks.py --states AL

Mais amostras:
    python audit_cloud_masks.py --samples-per-state 9
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from rasterio.mask import mask as rio_mask
from rasterio.warp import reproject, Resampling


# ============================================================
# CONFIGURAÇÃO
# ============================================================

STATES = [
    "AL",
    "BA",
    "MT",
    "MG-SP-RJ",
    "PI-PE-CE",
    "RS",
]


DOWNLOAD_ROOT = Path(r"F:\Downloads")

AOI_ROOT = Path(
    r"E:\5.coverage_otimization\occ-2024-2\code\APA-input\recapture"
)

OUTPUT_ROOT = DOWNLOAD_ROOT / "cloud_mask_audit"


# Ajustado conforme a estrutura utilizada pela heurística
AOI_RELATIVE_PATHS = {

    "AL": [
        Path("AL") / "multi-polygon-reproj.shp",
    ],

    "BA": [
        Path("BA") / "ucs_bahia_31984.shp",
    ],

    "MT": [
        Path("MT") / "ucs_pantanal_mt_31981.shp",
        Path("MT") / "ucs_pantanal_mg_31981.shp",
        Path("MG") / "ucs_pantanal_mg_31981.shp",
    ],

    "MG-SP-RJ": [
        Path("MG-SP-RJ") / "APA_Mantiqueira_mgrjsp_31983.shp",
    ],

    "PI-PE-CE": [
        Path("PI-PE-CE") / "ucs_pe-pi-ce_31984.shp",
    ],

    "RS": [
        Path("RS") / "ibirapuita_31982.shp",
    ],
}


# Vamos observar esses thresholds sem alterar o experimento.
THRESHOLDS = [
    0,
    5,
    10,
    20,
    30,
    40,
    50,
    60,
    70,
    80,
    90,
]


# ============================================================
# UTILITÁRIOS
# ============================================================

def find_zip_member(names: list[str], suffix: str) -> str:
    """
    Localiza um arquivo dentro do ZIP pelo sufixo.
    """

    matches = [
        name
        for name in names
        if name.endswith(suffix)
    ]

    if len(matches) == 0:
        raise RuntimeError(
            f"Nenhum arquivo terminado em '{suffix}' encontrado."
        )

    if len(matches) > 1:
        print(
            f"[AVISO] Mais de um arquivo '*{suffix}' encontrado. "
            f"Usando o primeiro."
        )

    return matches[0]


def resolve_aoi(
    state: str,
    aoi_root: Path,
) -> Path:
    """
    Localiza o shapefile da região.
    """

    candidates = AOI_RELATIVE_PATHS[state]

    for relative_path in candidates:

        candidate = aoi_root / relative_path

        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"AOI não encontrada para {state}.\n"
        f"Diretório base testado: {aoi_root}"
    )


def get_catalog_path(
    state: str,
    download_root: Path,
) -> Path:
    """
    Caminho utilizado atualmente pela heurística.
    """

    return (
        download_root
        / state
        / "heuristic_sensitivity_v214"
        / "base"
        / "preprocessed_catalog.json"
    )


def load_catalog(
    state: str,
    download_root: Path,
) -> list[dict]:

    catalog_path = get_catalog_path(
        state,
        download_root,
    )

    if not catalog_path.is_file():
        raise FileNotFoundError(
            f"Catálogo não encontrado:\n{catalog_path}"
        )

    with catalog_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    return data


# ============================================================
# SELEÇÃO DAS CENAS
# ============================================================

def select_representative_scenes(
    catalog: list[dict],
    number_of_samples: int,
) -> list[tuple[str, dict]]:
    """
    Seleciona cenas distribuídas ao longo do cloud_coverage.

    Para 5 amostras, aproximadamente:
        mínimo
        Q1
        mediana
        Q3
        máximo
    """

    valid_items = []

    for item in catalog:

        if item.get("preprocess_status") != "ok":
            continue

        cloud = item.get(
            "baseline_cloud_coverage"
        )

        source_zip = item.get(
            "source_zip"
        )

        if cloud is None:
            continue

        if not source_zip:
            continue

        valid_items.append(item)

    valid_items.sort(
        key=lambda item: float(
            item["baseline_cloud_coverage"]
        )
    )

    if not valid_items:
        return []

    number_of_samples = max(
        1,
        min(
            number_of_samples,
            len(valid_items),
        ),
    )

    positions = np.linspace(
        0,
        len(valid_items) - 1,
        number_of_samples,
    )

    selected_indices = []

    for position in positions:

        index = int(
            round(float(position))
        )

        if index not in selected_indices:
            selected_indices.append(index)

    result = []

    for index in selected_indices:

        percentile = (
            100.0
            * index
            / max(
                1,
                len(valid_items) - 1,
            )
        )

        label = (
            f"q{int(round(percentile)):02d}"
        )

        result.append(
            (
                label,
                valid_items[index],
            )
        )

    return result


# ============================================================
# ZIP
# ============================================================

def extract_visual_files(
    zip_path: Path,
    temp_dir: Path,
) -> tuple[Path, Path]:
    """
    Extrai somente:
      - máscara de nuvens;
      - composição colorida.
    """

    with zipfile.ZipFile(
        zip_path,
        "r",
    ) as zip_file:

        bad_file = zip_file.testzip()

        if bad_file:
            raise zipfile.BadZipFile(
                f"CRC inválido em {bad_file}"
            )

        names = zip_file.namelist()

        cloud_member = find_zip_member(
            names,
            "MSK_CLDPRB_20m.jp2",
        )

        tci_member = find_zip_member(
            names,
            "TCI_10m.jp2",
        )

        extracted = []

        for member in [
            cloud_member,
            tci_member,
        ]:

            destination = (
                temp_dir
                / Path(member).name
            )

            with zip_file.open(
                member
            ) as source:

                with destination.open(
                    "wb"
                ) as target:

                    shutil.copyfileobj(
                        source,
                        target,
                    )

            extracted.append(destination)

    return (
        extracted[0],
        extracted[1],
    )


# ============================================================
# AOI / RASTER
# ============================================================

def geometries_for_raster(
    aoi: gpd.GeoDataFrame,
    raster_crs,
) -> list[dict]:

    projected = aoi.to_crs(
        raster_crs
    )

    geometries = []

    for geometry in projected.geometry:

        if geometry is None:
            continue

        if geometry.is_empty:
            continue

        geometries.append(
            geometry.__geo_interface__
        )

    return geometries


def clip_raster(
    raster_path: Path,
    aoi: gpd.GeoDataFrame,
):

    with rasterio.open(
        raster_path
    ) as source:

        if source.crs is None:
            raise ValueError(
                f"Raster sem CRS: {raster_path}"
            )

        geometries = geometries_for_raster(
            aoi,
            source.crs,
        )

        clipped, transform = rio_mask(
            source,
            geometries,
            crop=True,
            filled=False,
        )

        return (
            clipped,
            transform,
            source.crs,
        )


# ============================================================
# RGB
# ============================================================

def prepare_rgb(
    tci_data: np.ma.MaskedArray,
) -> np.ndarray:
    """
    Converte o TCI para RGB uint8.
    """

    data = np.ma.filled(
        tci_data[:3],
        0,
    ).astype(np.float32)

    rgb = np.moveaxis(
        data,
        0,
        -1,
    )

    if rgb.size == 0:

        return np.zeros(
            (1, 1, 3),
            dtype=np.uint8,
        )

    maximum = np.nanmax(rgb)

    # TCI normalmente já está em 0–255.
    if maximum <= 255:

        return np.clip(
            rgb,
            0,
            255,
        ).astype(np.uint8)

    # Caso excepcional:
    # stretch visual por banda.
    result = np.zeros_like(
        rgb,
        dtype=np.float32,
    )

    for band in range(3):

        values = rgb[..., band]

        positive = values[
            values > 0
        ]

        if positive.size == 0:
            continue

        low, high = np.percentile(
            positive,
            [2, 98],
        )

        if high <= low:
            continue

        result[..., band] = np.clip(
            (values - low)
            / (high - low),
            0,
            1,
        )

    return (
        result * 255
    ).astype(np.uint8)


# ============================================================
# ESTATÍSTICA DA MÁSCARA
# ============================================================

def get_mask_values(
    cloud_data: np.ma.MaskedArray,
) -> np.ndarray:

    band = np.ma.asarray(
        cloud_data[0]
    )

    values = band.compressed()

    return values.astype(
        np.float64
    )


def calculate_statistics(
    values: np.ndarray,
    thresholds: list[float],
) -> dict:

    if values.size == 0:

        raise ValueError(
            "Não existem pixels válidos "
            "dentro da AOI."
        )

    unique_values = np.unique(
        values
    )

    result = {

        "pixels":
            int(values.size),

        "min":
            float(np.min(values)),

        "max":
            float(np.max(values)),

        "unique_values":
            int(unique_values.size),

        "mean":
            float(np.mean(values)),

        "p10":
            float(np.percentile(
                values,
                10,
            )),

        "p25":
            float(np.percentile(
                values,
                25,
            )),

        "p50":
            float(np.percentile(
                values,
                50,
            )),

        "p75":
            float(np.percentile(
                values,
                75,
            )),

        "p90":
            float(np.percentile(
                values,
                90,
            )),

        "zero_pct":
            float(
                np.mean(
                    values == 0
                )
                * 100.0
            ),
    }

    for threshold in thresholds:

        key = (
            f"gt_{threshold}_pct"
            .replace(
                ".",
                "p",
            )
        )

        result[key] = float(
            np.mean(
                values > threshold
            )
            * 100.0
        )

    return result


# ============================================================
# REPROJEÇÃO DA MÁSCARA PARA O TCI
# ============================================================

def mask_to_tci_grid(
    cloud_data,
    cloud_transform,
    cloud_crs,
    rgb_shape,
    tci_transform,
    tci_crs,
):

    source_array = np.ma.filled(
        cloud_data[0],
        0,
    ).astype(
        np.float32
    )

    destination = np.zeros(
        rgb_shape,
        dtype=np.float32,
    )

    reproject(

        source=source_array,

        destination=destination,

        src_transform=cloud_transform,

        src_crs=cloud_crs,

        dst_transform=tci_transform,

        dst_crs=tci_crs,

        resampling=Resampling.nearest,
    )

    return destination


# ============================================================
# VISUALIZAÇÃO
# ============================================================

def save_visualizations(
    output_dir: Path,
    stem: str,
    rgb: np.ndarray,
    cloud_data,
    cloud_on_rgb: np.ndarray,
    catalog_cloud: float,
    computed_cloud: float,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    mask_image = np.ma.filled(
        cloud_data[0].astype(np.float32),
        np.nan,
    ).astype(float)

    # ------------------------------
    # TCI isolado
    # ------------------------------

    plt.imsave(
        output_dir
        / f"{stem}_tci.png",
        rgb,
    )

    # ------------------------------
    # Máscara isolada
    # ------------------------------

    plt.imsave(

        output_dir
        / f"{stem}_mask.png",

        mask_image,

        cmap="gray",

        vmin=0,

        vmax=100,
    )

    # ------------------------------
    # Overlay
    # ------------------------------

    fig, ax = plt.subplots(
        figsize=(10, 10)
    )

    ax.imshow(rgb)

    alpha = np.where(
        cloud_on_rgb > 0,
        0.50,
        0.0,
    )

    ax.imshow(
        cloud_on_rgb,
        cmap="magma",
        vmin=0,
        vmax=100,
        alpha=alpha,
    )

    ax.axis("off")

    fig.tight_layout(
        pad=0
    )

    fig.savefig(

        output_dir
        / f"{stem}_overlay.png",

        dpi=180,

        bbox_inches="tight",

        pad_inches=0,
    )

    plt.close(fig)

    # ------------------------------
    # Painel comparativo
    # ------------------------------

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 7),
    )

    # Imagem
    axes[0].imshow(rgb)

    axes[0].set_title(
        "Imagem"
    )

    # Máscara
    mask_plot = axes[1].imshow(

        mask_image,

        cmap="viridis",

        vmin=0,

        vmax=100,
    )

    axes[1].set_title(
        "Máscara de nuvens"
    )

    # colorbar
    fig.colorbar(
        mask_plot,
        ax=axes[1],
        fraction=0.046,
        pad=0.04,
        label="Valor da máscara",
    )

    # Overlay
    axes[2].imshow(rgb)

    axes[2].imshow(

        cloud_on_rgb,

        cmap="magma",

        vmin=0,

        vmax=100,

        alpha=alpha,
    )

    axes[2].set_title(
        "Máscara sobre a imagem"
    )

    for axis in axes:
        axis.axis("off")

    title = (

        f"{stem}\n"

        f"Cobertura registrada = "
        f"{catalog_cloud:.2f}% | "

        f"pixels > 0 = "
        f"{computed_cloud:.2f}%"
    )

    fig.suptitle(
        title,
        fontsize=11,
    )

    fig.tight_layout()

    fig.savefig(

        output_dir
        / f"{stem}_comparison.png",

        dpi=180,

        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# PROCESSAMENTO DE UMA CENA
# ============================================================

def process_scene(
    state: str,
    sample_role: str,
    item: dict,
    aoi: gpd.GeoDataFrame,
    state_output: Path,
    thresholds: list[float],
) -> dict:

    zip_path = Path(
        item["source_zip"]
    )

    if not zip_path.is_file():

        # fallback caso o catálogo contenha
        # somente nome ou caminho antigo

        possible_path = (
            DOWNLOAD_ROOT
            / state
            / "products"
            / zip_path.name
        )

        if possible_path.is_file():
            zip_path = possible_path

        else:
            raise FileNotFoundError(
                f"ZIP não encontrado: {zip_path}"
            )

    with tempfile.TemporaryDirectory(
        prefix="cloud_mask_audit_"
    ) as temporary_directory:

        temporary_directory = Path(
            temporary_directory
        )

        cloud_path, tci_path = (
            extract_visual_files(
                zip_path,
                temporary_directory,
            )
        )

        (
            cloud_data,
            cloud_transform,
            cloud_crs,
        ) = clip_raster(
            cloud_path,
            aoi,
        )

        (
            tci_data,
            tci_transform,
            tci_crs,
        ) = clip_raster(
            tci_path,
            aoi,
        )

        values = get_mask_values(
            cloud_data
        )

        stats = calculate_statistics(
            values,
            thresholds,
        )

        rgb = prepare_rgb(
            tci_data
        )

        cloud_on_rgb = mask_to_tci_grid(

            cloud_data,

            cloud_transform,

            cloud_crs,

            rgb.shape[:2],

            tci_transform,

            tci_crs,
        )

        catalog_cloud_fraction = float(
            item.get(
                "baseline_cloud_coverage",
                0.0,
            )
        )

        catalog_cloud_percent = (
            catalog_cloud_fraction
            * 100.0
        )

        stem = (
            f"{sample_role}_"
            f"{zip_path.stem}"
        )

        save_visualizations(

            state_output,

            stem,

            rgb,

            cloud_data,

            cloud_on_rgb,

            catalog_cloud_percent,

            stats["gt_0_pct"],
        )

    row = {

        "state":
            state,

        "sample_role":
            sample_role,

        "filename":
            zip_path.name,

        "catalog_cloud_pct":
            catalog_cloud_percent,

        "geographic_coverage_pct":
            float(
                item.get(
                    "geographic_coverage",
                    0.0,
                )
            )
            * 100.0,

        "effective_coverage_pct":
            float(
                item.get(
                    "effective_coverage",
                    0.0,
                )
            )
            * 100.0,
    }

    row.update(
        stats
    )

    return row


# ============================================================
# CSV
# ============================================================

def save_csv(
    output_path: Path,
    rows: list[dict],
):

    if not rows:
        return

    fieldnames = list(
        rows[0].keys()
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


# ============================================================
# ARGUMENTOS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(

        description=(
            "Auditoria das máscaras de "
            "nuvem utilizadas pela heurística."
        )
    )

    parser.add_argument(

        "--states",

        nargs="*",

        default=STATES,
    )

    parser.add_argument(

        "--download-root",

        default=str(
            DOWNLOAD_ROOT
        ),
    )

    parser.add_argument(

        "--aoi-root",

        default=str(
            AOI_ROOT
        ),
    )

    parser.add_argument(

        "--output-dir",

        default=str(
            OUTPUT_ROOT
        ),
    )

    parser.add_argument(

        "--samples-per-state",

        type=int,

        default=5,
    )

    parser.add_argument(

        "--thresholds",

        nargs="*",

        type=float,

        default=THRESHOLDS,
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_arguments()

    download_root = Path(
        args.download_root
    )

    aoi_root = Path(
        args.aoi_root
    )

    output_root = Path(
        args.output_dir
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    errors = []

    # --------------------------------------------------------
    # REGIÕES
    # --------------------------------------------------------

    for raw_state in args.states:

        state = raw_state.upper()

        print()
        print("=" * 70)
        print(f"REGIÃO: {state}")
        print("=" * 70)

        if state not in STATES:

            print(
                f"[ERRO] Região desconhecida: {state}"
            )

            continue

        try:

            # ------------------------------------------------
            # AOI
            # ------------------------------------------------

            aoi_path = resolve_aoi(
                state,
                aoi_root,
            )

            print(
                f"AOI: {aoi_path}"
            )

            aoi = gpd.read_file(
                aoi_path
            )

            if aoi.empty:

                raise ValueError(
                    "AOI vazia."
                )

            if aoi.crs is None:

                raise ValueError(
                    "AOI sem CRS."
                )

            # ------------------------------------------------
            # CATÁLOGO
            # ------------------------------------------------

            catalog = load_catalog(
                state,
                download_root,
            )

            samples = (
                select_representative_scenes(
                    catalog,
                    args.samples_per_state,
                )
            )

            if not samples:

                print(
                    "[AVISO] Nenhuma cena válida encontrada."
                )

                continue

            state_output = (
                output_root
                / state
            )

            # ------------------------------------------------
            # CENAS
            # ------------------------------------------------

            for (
                sample_role,
                item,
            ) in samples:

                try:

                    row = process_scene(

                        state,

                        sample_role,

                        item,

                        aoi,

                        state_output,

                        args.thresholds,
                    )

                    results.append(
                        row
                    )

                    print(
                        f"[OK] {sample_role} | "
                        f"{row['filename']}"
                    )

                    print(
                        f"     cloud catálogo: "
                        f"{row['catalog_cloud_pct']:.2f}%"
                    )

                    print(
                        f"     máscara > 0: "
                        f"{row['gt_0_pct']:.2f}%"
                    )

                    print(
                        f"     valores únicos: "
                        f"{row['unique_values']}"
                    )

                    print(
                        f"     intervalo: "
                        f"{row['min']:.0f} – "
                        f"{row['max']:.0f}"
                    )

                except Exception as error:

                    print(
                        f"[ERRO] "
                        f"{item.get('filename')} | "
                        f"{error}"
                    )

                    errors.append({

                        "state":
                            state,

                        "filename":
                            item.get(
                                "filename",
                                "",
                            ),

                        "error":
                            str(error),
                    })

        except Exception as error:

            print(
                f"[ERRO] {state}: {error}"
            )

            errors.append({

                "state":
                    state,

                "filename":
                    "",

                "error":
                    str(error),
            })

    # --------------------------------------------------------
    # RESULTADOS
    # --------------------------------------------------------

    save_csv(

        output_root
        / "mask_audit_summary.csv",

        results,
    )

    save_csv(

        output_root
        / "mask_audit_errors.csv",

        errors,
    )

    print()
    print("=" * 70)
    print("FINALIZADO")
    print("=" * 70)

    print(
        f"Saída: {output_root}"
    )

    print(
        f"Cenas auditadas: {len(results)}"
    )

    print(
        f"Erros: {len(errors)}"
    )

    print()

    print(
        "Veja principalmente os arquivos *_comparison.png "
        "e mask_audit_summary.csv."
    )


if __name__ == "__main__":
    main()