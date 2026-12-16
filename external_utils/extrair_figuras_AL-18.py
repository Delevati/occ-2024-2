#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom
from rasterio.windows import Window

import fiona
from shapely.geometry import shape, box, mapping
from shapely.ops import unary_union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURAÇÕES
# ============================================================

ROOT_DEFAULT = r"F:\Downloads"
OUT_DEFAULT = "img"

AOI_DEFAULT = (
    r"E:\5.coverage_otimization\occ-2024-2"
    r"\code\APA-input\recapture\AL\multi-polygon-reproj.shp"
)

RGB_DEFAULT = r"F:\Downloads\RECUPERACAO_RGB\AL\products"

EXPERIMENT = "heuristic_sensitivity_v214"
MOSAIC_ID = "mosaic_18"
TILES = ("T24LZR", "T24LZQ")

OUTPUT_FILENAME = "al_ref_mosaic1.png"

MAX_RASTER_SIZE = 2200
DPI = 300

COLOR_AOI = "#00CEDD"
COLOR_BORDER = "#B8BDC3"
COLOR_BG = "#E5E5E5"
COLOR_TITLE = "#1B3146"
COLOR_TEXT = "#2F3A45"


# ============================================================
# UTILITÁRIOS
# ============================================================

def read_json(path):
    with Path(path).open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def pct(value):
    return f"{100 * float(value):.2f}%".replace(".", ",")


def pp(value):
    return f"{100 * float(value):.2f} p.p.".replace(".", ",")


def load_aoi(path, target_crs):
    geoms = []

    with fiona.open(str(path)) as src:
        source_crs = src.crs_wkt or src.crs

        for feat in src:
            if feat["geometry"] is None:
                continue

            geom = transform_geom(
                source_crs,
                target_crs,
                feat["geometry"]
            )

            geoms.append(shape(geom))

    aoi = unary_union(geoms)

    if aoi.is_empty or aoi.area <= 0:
        raise ValueError("Geometria da AoI inválida.")

    return aoi


def draw_outline(ax, geom, color=COLOR_AOI, lw=1.4):
    if geom.geom_type == "Polygon":
        x, y = geom.exterior.xy
        ax.plot(x, y, color=color, linewidth=lw, zorder=5)

        for ring in geom.interiors:
            x, y = ring.xy
            ax.plot(x, y, color=color, linewidth=lw, zorder=5)

    elif geom.geom_type == "MultiPolygon":
        for part in geom.geoms:
            draw_outline(ax, part, color, lw)


def find_tci(rgb_root, filename):
    product = filename.removesuffix(".zip")
    folder = rgb_root / product

    matches = list(folder.rglob("*TCI_10m.jp2"))

    if len(matches) != 1:
        raise RuntimeError(
            f"Esperado um TCI em {folder}; encontrados {len(matches)}."
        )

    return matches[0]


# ============================================================
# RESULTADOS ORIGINAIS DA HEURÍSTICA
# ============================================================

def load_experiment(root):
    exp = root / "AL" / EXPERIMENT
    baseline = exp / "scenarios" / "baseline"

    opt = read_json(
        baseline / "optimization_parameters.json"
    )

    logs = read_json(
        baseline / "all_processed_images_log.json"
    )

    group = next(
        g for g in opt["mosaic_groups"]
        if g["group_id"] == MOSAIC_ID
    )

    filenames = []

    for tile in TILES:
        matches = [
            name for name in group["images"]
            if tile in name
        ]

        if len(matches) != 1:
            raise ValueError(f"Componente ambígua: {tile}")

        filenames.append(matches[0])

    if len(group["images"]) != 2:
        raise ValueError("O mosaico deve possuir duas componentes.")

    metrics = []

    for name in filenames:
        item = next(
            record for record in logs
            if record["filename"] == name
        )

        m = {
            "filename": name,
            "A_i": float(item["geographic_coverage"]),
            "P_i": float(item["valid_pixels_percentage"]),
            "N_i": float(item["cloud_coverage"]),
            "Q_i": float(item["quality_factor"]),
            "E_i": float(item["effective_coverage"]),
        }

        if not np.isclose(
            m["Q_i"], (1 - m["N_i"]) * m["P_i"]
        ):
            raise ValueError(f"Qualidade inconsistente: {name}")

        if not np.isclose(
            m["E_i"], m["A_i"] * m["P_i"]
        ):
            raise ValueError(f"Efetividade inconsistente: {name}")

        metrics.append(m)

    return exp, group, filenames, metrics


# ============================================================
# LEITURA DOS RASTERS PARA VISUALIZAÇÃO
# ============================================================

def read_raster(path, rgb=False):
    with rasterio.open(path) as src:

        factor = min(
            1.0,
            MAX_RASTER_SIZE / max(src.width, src.height)
        )

        height = max(1, round(src.height * factor))
        width = max(1, round(src.width * factor))

        if rgb:
            data = src.read(
                [1, 2, 3],
                out_shape=(3, height, width),
                resampling=Resampling.nearest
            )

            # TCI original: RGB uint8.
            # Sem ajuste artificial de contraste.
            data = np.moveaxis(data, 0, -1)

        else:
            data = src.read(
                1,
                out_shape=(height, width),
                masked=True,
                resampling=Resampling.nearest
            )

            # Probabilidade original 0–100.
            # Normalização exclusivamente visual para [0,1].
            data = np.ma.masked_outside(data, 0, 100)
            data = data.astype(np.float32) / 100.0

        return data, src.bounds, src.crs


# ============================================================
# AUDITORIA DOS PIXELS VÁLIDOS
# ============================================================

def audit_pixels(tci_path, aoi, overlap):
    """
    Reproduz o critério original da heurística:

        pixel válido = primeira banda do TCI > 0

    Contabiliza separadamente os pixels dentro da AoI
    e dentro da região de sobreposição geométrica.

    A leitura em blocos evita carregar o TCI inteiro na RAM.
    """

    counts = {
        "aoi_total": 0,
        "aoi_valid": 0,
        "overlap_total": 0,
        "overlap_valid": 0
    }

    aoi_mapping = mapping(aoi)
    overlap_mapping = mapping(overlap)

    with rasterio.open(tci_path) as src:

        for row in range(0, src.height, 512):
            height = min(512, src.height - row)

            window = Window(
                0, row, src.width, height
            )

            transform = src.window_transform(window)

            data = src.read(
                1,
                window=window,
                masked=False
            )

            valid = data > 0

            mask_aoi = geometry_mask(
                [aoi_mapping],
                out_shape=data.shape,
                transform=transform,
                invert=True,
                all_touched=False
            )

            counts["aoi_total"] += int(mask_aoi.sum())
            counts["aoi_valid"] += int(
                (mask_aoi & valid).sum()
            )

            if not overlap.is_empty:
                mask_overlap = geometry_mask(
                    [overlap_mapping],
                    out_shape=data.shape,
                    transform=transform,
                    invert=True,
                    all_touched=False
                )

                counts["overlap_total"] += int(
                    mask_overlap.sum()
                )

                counts["overlap_valid"] += int(
                    (mask_overlap & valid).sum()
                )

    counts["P_i"] = (
        counts["aoi_valid"] / counts["aoi_total"]
        if counts["aoi_total"] else np.nan
    )

    counts["invalid_overlap_ratio"] = (
        1 - counts["overlap_valid"] / counts["overlap_total"]
        if counts["overlap_total"] else np.nan
    )

    invalid_aoi = (
        counts["aoi_total"] - counts["aoi_valid"]
    )

    invalid_overlap = (
        counts["overlap_total"] - counts["overlap_valid"]
    )

    counts["invalid_aoi"] = invalid_aoi
    counts["invalid_overlap"] = invalid_overlap

    counts["invalid_concentration"] = (
        invalid_overlap / invalid_aoi
        if invalid_aoi else np.nan
    )

    return counts


# ============================================================
# GEOMETRIA DO MOSAICO
# ============================================================

def compute_geometry(aoi, footprints, metrics, group):

    cov1 = aoi.intersection(footprints[0])
    cov2 = aoi.intersection(footprints[1])

    overlap = cov1.intersection(cov2)
    union = unary_union([cov1, cov2])

    total = aoi.area

    A_j = union.area / total
    A_j_calc = A_j

    Q_j = np.mean([
        item["Q_i"] for item in metrics
    ])

    if not np.isclose(
        A_j, A_j_calc, atol=0.002
    ):
        print(
            "[AVISO] Divergência entre a união "
            "recalculada e a registrada no JSON."
        )

    result = {
        "A_j": A_j,
        "A_j_calc": A_j_calc,
        "Q_j": Q_j,
        "E_j": A_j * Q_j,
        "overlap": overlap.area / total,
        "gain": cov2.difference(cov1).area / total
    }

    return result, overlap


# ============================================================
# FIGURA
# ============================================================

def make_figure(
    out_dir, aoi, rgb_records, mask_records,
    metrics, mosaic
):

    fig = plt.figure(
        figsize=(13.5, 8.6),
        facecolor="white"
    )

    gs = fig.add_gridspec(
        3, 3,
        width_ratios=[1.0, 1.0, 1.12],
        height_ratios=[1.0, 1.0, 0.10],
        left=0.045,
        right=0.97,
        top=0.95,
        bottom=0.055,
        wspace=0.12,
        hspace=0.11
    )

    x0, y0, x1, y1 = aoi.bounds
    pad = 0.055 * max(x1 - x0, y1 - y0)

    extent = (
        x0 - pad, x1 + pad,
        y0 - pad, y1 + pad
    )

    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad(COLOR_BG)

    titles = [
        "T24LZR — Inicial",
        "T24LZQ — Adicionada"
    ]

    for col in range(2):

        for row, records in enumerate(
            [rgb_records, mask_records]
        ):

            ax = fig.add_subplot(gs[row, col])

            data, bounds, crs = records[col]

            footprint = box(
                bounds.left, bounds.bottom,
                bounds.right, bounds.top
            )

            ax.set_facecolor(COLOR_BG)

            options = {}

            if row == 1:
                options = {
                    "cmap": cmap,
                    "vmin": 0,
                    "vmax": 1
                }

            im = ax.imshow(
                data,
                extent=[
                    bounds.left,
                    bounds.right,
                    bounds.bottom,
                    bounds.top
                ],
                origin="upper",
                interpolation="nearest",
                **options
            )

            if row == 1:
                mask_im = im

            draw_outline(
                ax, footprint,
                color=COLOR_BORDER, lw=0.8
            )

            draw_outline(ax, aoi)

            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_aspect("equal")

            ax.set_xticks([])
            ax.set_yticks([])

            if row == 0:
                ax.set_title(
                    titles[col],
                    fontsize=14,
                    color=COLOR_TITLE,
                    pad=9
                )

            if col == 0:
                ax.set_ylabel(
                    "RGB" if row == 0 else "Máscara",
                    fontsize=12,
                    color=COLOR_TITLE,
                    labelpad=8
                )

            for spine in ax.spines.values():
                spine.set_color(COLOR_BORDER)
                spine.set_linewidth(0.7)

    # Barra de escala das máscaras.
    # Sem legenda textual adicional.

    cb_container = fig.add_subplot(gs[2, :2])
    cb_container.axis("off")

    cax = cb_container.inset_axes(
        [0.18, 0.48, 0.64, 0.28]
    )

    cb = fig.colorbar(
        mask_im,
        cax=cax,
        orientation="horizontal",
        ticks=[0, 0.25, 0.50, 0.75, 1]
    )

    cb.set_ticklabels(
        ["0", "0,25", "0,50", "0,75", "1"]
    )

    cb.ax.tick_params(labelsize=11, length=3)

    # Painel quantitativo.

    info = fig.add_subplot(gs[:, 2])
    info.axis("off")
    info.set_xlim(0, 1)
    info.set_ylim(0, 1)

    info.text(
        0, 0.94, "Atributos individuais",
        fontsize=16, weight="bold",
        color=COLOR_TITLE
    )

    info.text(
        0.69, 0.86, "LZR",
        fontsize=12, weight="bold", ha="right"
    )

    info.text(
        1.0, 0.86, "LZQ",
        fontsize=12, weight="bold", ha="right"
    )

    for index, key in enumerate(
        ["A_i", "P_i", "N_i", "Q_i", "E_i"]
    ):

        y = 0.79 - index * 0.067

        info.text(
            0, y, f"${key}$",
            fontsize=15,
            color=COLOR_TITLE
        )

        info.text(
            0.69, y, pct(metrics[0][key]),
            fontsize=13,
            ha="right",
            color=COLOR_TEXT
        )

        info.text(
            1.0, y, pct(metrics[1][key]),
            fontsize=13,
            ha="right",
            color=COLOR_TEXT
        )

    info.plot(
        [0, 1], [0.47, 0.47],
        color=COLOR_BORDER,
        linewidth=0.9
    )

    info.text(
        0, 0.42, "Mosaico candidato 18",
        fontsize=16,
        weight="bold",
        color=COLOR_TITLE
    )

    rows = [
        (r"$A_j$", pct(mosaic["A_j"])),
        (r"$Q_j$", pct(mosaic["Q_j"])),
        (r"$E_j$", pct(mosaic["E_j"])),
        ("Sobreposição", pct(mosaic["overlap"])),
        ("Ganho espacial", pp(mosaic["gain"]))
    ]

    for index, (label, value) in enumerate(rows):

        y = 0.35 - index * 0.066

        info.text(
            0, y, label,
            fontsize=13,
            color=COLOR_TITLE
        )

        info.text(
            1.0, y, value,
            fontsize=13,
            ha="right",
            color=COLOR_TEXT
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    output = out_dir / OUTPUT_FILENAME

    fig.savefig(
        output,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.08,
        facecolor="white"
    )

    plt.close(fig)

    print(f"\n[OK] {output}")


# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--aoi", default=AOI_DEFAULT)
    ap.add_argument("--rgb-root", default=RGB_DEFAULT)

    args = ap.parse_args()

    exp, group, filenames, metrics = load_experiment(
        Path(args.root)
    )

    rgb_root = Path(args.rgb_root)

    rgb_records = []
    mask_records = []
    tci_paths = []
    footprints = []

    for name in filenames:

        safe = name.removesuffix(".zip")

        mask_path = (
            exp / "base" / "mask_cache"
            / safe / "MSK_CLDPRB_20m.jp2"
        )

        tci_path = find_tci(rgb_root, name)

        print(f"\n[RGB] {tci_path}")
        print(f"[MASK] {mask_path}")

        rgb = read_raster(tci_path, rgb=True)
        mask = read_raster(mask_path, rgb=False)

        if rgb[2] != mask[2]:
            raise ValueError(
                f"CRS diferentes entre RGB e máscara: {name}"
            )

        if not np.allclose(
            tuple(rgb[1]),
            tuple(mask[1]),
            atol=0.1,
            rtol=0
        ):
            raise ValueError(
                f"Extensões diferentes entre RGB e máscara: {name}"
            )

        rgb_records.append(rgb)
        mask_records.append(mask)
        tci_paths.append(tci_path)

        footprints.append(box(*rgb[1]))

    crs = rgb_records[0][2]

    if rgb_records[1][2] != crs:
        raise ValueError("As duas componentes possuem CRS diferentes.")

    aoi = load_aoi(
        Path(args.aoi),
        crs.to_string()
    )

    mosaic, overlap = compute_geometry(
        aoi, footprints, metrics, group
    )

    # Auditoria independente dos TCI.
    # Os atributos do JSON NÃO são modificados.

    print("\n===== AUDITORIA DOS PIXELS =====")

    for tile, path, m in zip(
        TILES, tci_paths, metrics
    ):

        audit = audit_pixels(path, aoi, overlap)

        print(f"\n--- {tile} ---")

        print(
            f"Pixels válidos no JSON: "
            f"{pct(m['P_i'])}"
        )

        print(
            f"Pixels válidos recalculados: "
            f"{pct(audit['P_i'])}"
        )

        print(
            f"Diferença: "
            f"{pp(audit['P_i'] - m['P_i'])}"
        )

        print(
            f"Pixels totais na AoI: "
            f"{audit['aoi_total']:,}"
        )

        print(
            f"Pixels inválidos na AoI: "
            f"{audit['invalid_aoi']:,}"
        )

        print(
            f"Pixels totais na sobreposição: "
            f"{audit['overlap_total']:,}"
        )

        print(
            f"Pixels inválidos na sobreposição: "
            f"{audit['invalid_overlap']:,}"
        )

        print(
            f"Proporção inválida da sobreposição: "
            f"{pct(audit['invalid_overlap_ratio'])}"
        )

        if audit["invalid_aoi"] > 0:

            print(
                "Concentração dos pixels inválidos "
                "na sobreposição: "
                f"{pct(audit['invalid_concentration'])}"
            )

        else:
            print("Sem pixels inválidos na AoI.")

    print("\n===== MÉTRICAS DO MOSAICO =====")

    for key, value in mosaic.items():
        print(f"{key}: {value:.10f}")

    make_figure(
        Path(args.out),
        aoi,
        rgb_records,
        mask_records,
        metrics,
        mosaic
    )


if __name__ == "__main__":
    main()