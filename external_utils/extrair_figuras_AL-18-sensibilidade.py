import argparse
import json
from pathlib import Path
from datetime import date
from itertools import permutations

import fiona
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_geom

from shapely.geometry import shape
from shapely.ops import unary_union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


GREEN = "#24765A"
ORANGE = "#A85B17"
BLACK = "#202020"
RED = "#D32F2F"


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def signature(g):
    return frozenset(g["images"])


def dates(g):
    return tuple(sorted({
        p.split("_")[2][:8]
        for p in g["images"]
    }))


def jaccard(a, b):
    return len(a & b) / len(a | b) if a or b else 0.0


def similarity(a, b):
    a = list(map(signature, a))
    b = list(map(signature, b))

    n = max(len(a), len(b))

    a += [frozenset()] * (n - len(a))
    b += [frozenset()] * (n - len(b))

    return max(
        sum(jaccard(x, y) for x, y in zip(a, p)) / n
        for p in permutations(b)
    )


def align(groups):
    columns = []

    for day in sorted({
        dates(g)
        for row in groups
        for g in row
    }):

        rows = [
            [g for g in row if dates(g) == day]
            for row in groups
        ]

        n = max(map(len, rows))

        slots = [[g, None, None] for g in rows[0]]
        slots += [
            [None, None, None]
            for _ in range(n - len(slots))
        ]

        for r in (1, 2):

            candidates = rows[r] + [
                None
            ] * (n - len(rows[r]))

            def score(order):
                return sum(
                    (
                        2 * jaccard(
                            signature(g),
                            signature(s[0])
                        )
                        if s[0] else 0
                    )
                    +
                    (
                        jaccard(
                            signature(g),
                            signature(s[1])
                        )
                        if s[1] else 0
                    )
                    for g, s in zip(order, slots)
                    if g is not None
                )

            best = max(
                permutations(candidates),
                key=score
            )

            for s, g in zip(slots, best):
                s[r] = g

        columns.extend(
            (day, s) for s in slots
        )

    return columns


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--root", default=r"F:\Downloads")
    ap.add_argument("--out", default="img")

    ap.add_argument(
        "--regiao",
        default="AL",
        choices=[
            "AL", "RS", "MT", "BA",
            "MG-SP-RJ", "PI-PE-CE"
        ]
    )

    ap.add_argument(
        "--atributo",
        default="cloud",
        choices=["cloud", "valid"]
    )

    ap.add_argument(
        "--amplitude",
        choices=["01pp", "02p5pp", "05pp", "10pp"]
    )

    ap.add_argument("--reps", nargs=2, type=int)
    ap.add_argument("--aoi")
    ap.add_argument("--ref-json")

    args = ap.parse_args()

    root = Path(args.root)
    reg = args.regiao

    amp = args.amplitude or (
        "05pp" if reg == "AL" else "01pp"
    )

    reps = args.reps or (
        [10, 20] if reg == "AL" else [11, 12]
    )

    # ========================================================
    # RESULTADOS ORIGINAIS
    # ========================================================

    base = (
        root / reg
        / "heuristic_sensitivity_v214"
        / "base"
    )

    results = (
        root / "cplex_monte_carlo"
        / "results" / reg
    )

    # REF original, sem perturbacao, gamma = 0.5.

    ref_path = (
        Path(args.ref_json)
        if args.ref_json
        else root
        / "cplex_gamma_sensitivity"
        / "results" / reg
        / "gamma_0p5"
        / "cplex_result.json"
    )

    paths_json = [ref_path] + [
        results
        / f"mc_{args.atributo}_amp_{amp}_rep_{r:03d}"
        / "cplex_result.json"
        for r in reps
    ]

    runs = [read_json(p) for p in paths_json]

    for p, run in zip(paths_json, runs):

        if run["status"] != "OK":
            raise ValueError(
                f"Resultado nao concluido: {p}"
            )

        print(f"[JSON] {p}")

    if runs[0].get("scenario_id") != "baseline":
        raise ValueError(
            "O JSON de REF precisa corresponder ao baseline."
        )

    # Confirma os mesmos parametros do PLIM.

    for run in runs[1:]:
        for key in (
            "gamma",
            "theta_sobreposicao",
            "cloud_threshold",
            "max_groups",
            "image_exclusivity"
        ):

            if (
                runs[0]["model_parameters"][key]
                != run["model_parameters"][key]
            ):
                raise ValueError(
                    f"Parametros do PLIM diferentes: {key}"
                )

    groups = [
        sorted(
            run["selected_groups"],
            key=lambda g: (
                dates(g),
                sorted(g["images"])
            )
        )
        for run in runs
    ]

    catalog = {
        r["filename"]: r
        for r in read_json(
            base / "preprocessed_catalog.json"
        )
    }

    products = sorted({
        p
        for row in groups
        for g in row
        for p in g["images"]
    })

    paths = {
        p: (
            base / "mask_cache"
            / p.removesuffix(".zip")
            / "MSK_CLDPRB_20m.jp2"
        )
        for p in products
    }

    missing = [
        str(p)
        for p in paths.values()
        if not p.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Mascaras ausentes:\n" + "\n".join(missing)
        )

    # ========================================================
    # GEOMETRIA E ENQUADRAMENTO
    # ========================================================

    with rasterio.open(paths[products[0]]) as src:
        crs = src.crs

    manifest = read_json(
        base / "base_manifest.json"
    )

    with fiona.open(args.aoi or manifest["aoi"]) as shp:

        aoi = unary_union([
            shape(
                transform_geom(
                    shp.crs_wkt or shp.crs,
                    crs,
                    f["geometry"]
                )
            )
            for f in shp
            if f["geometry"]
        ])

    x0, y0, x1, y1 = aoi.bounds

    pad = 0.06 * max(
        x1 - x0,
        y1 - y0
    )

    left = x0 - pad
    bottom = y0 - pad
    right = x1 + pad
    top = y1 + pad

    # Grid comum exclusivamente para visualizacao.

    res = max(
        20,
        max(right - left, top - bottom) / 1400
    )

    w = int(np.ceil((right - left) / res))
    h = int(np.ceil((top - bottom) / res))

    transform = from_origin(
        left, top, res, res
    )

    extent = (
        left,
        left + w * res,
        top - h * res,
        top
    )

    # ========================================================
    # LEITURA DAS MASCARAS
    # ========================================================

    cache = {}

    for p, path in paths.items():

        arr = np.full(
            (h, w), 255, dtype=np.uint8
        )

        with rasterio.open(path) as src:

            reproject(
                rasterio.band(src, 1),
                arr,
                dst_transform=transform,
                dst_crs=crs,
                dst_nodata=255,
                resampling=Resampling.nearest
            )

        arr[arr > 100] = 255

        # Quando o TCI exato estiver disponivel,
        # identifica os pixels invalidos.

        tci_dir = (
            root / "RECUPERACAO_RGB"
            / reg / "products"
            / p.removesuffix(".zip")
        )

        tci = next(
            tci_dir.rglob("*TCI_10m.jp2"),
            None
        )

        if tci:

            red = np.zeros(
                (h, w), dtype=np.uint8
            )

            with rasterio.open(tci) as src:

                reproject(
                    rasterio.band(src, 1),
                    red,
                    dst_transform=transform,
                    dst_crs=crs,
                    dst_nodata=0,
                    resampling=Resampling.nearest
                )

            arr[red == 0] = 255

        cache[p] = arr

        print(
            f"[MASK] {p} | "
            f"TCI: {'sim' if tci else 'nao'}"
        )

    # ========================================================
    # COMPOSICAO VISUAL
    # ========================================================

    def compose(g):

        out = np.full(
            (h, w), 255, dtype=np.uint8
        )

        # Prioridade pela proporcao original de pixels validos.
        # A mesma composicao sempre produz a mesma figura.

        ordered = sorted(
            g["images"],
            key=lambda p: (
                -catalog[p]["valid_pixels_percentage"],
                p
            )
        )

        for p in ordered:

            arr = cache[p]

            fill = (
                (out == 255)
                & (arr != 255)
            )

            out[fill] = arr[fill]

        return np.ma.masked_equal(out, 255)

    # ========================================================
    # COMPARACAO ESTRUTURAL COM REF
    # ========================================================

    ref_signatures = set(
        map(signature, groups[0])
    )

    ref_dates = set(
        map(dates, groups[0])
    )

    ids = {
        p: f"C{i:02d}"
        for i, p in enumerate(products, 1)
    }

    cols = align(groups)

    labels = ["REF"] + [
        f"Repetição {r:02d}"
        for r in reps
    ]

    mc = (
        "MC-N"
        if args.atributo == "cloud"
        else "MC-P"
    )

    amp_label = {
        "01pp": "1",
        "02p5pp": "2,5",
        "05pp": "5",
        "10pp": "10"
    }[amp]

    z0 = float(
        runs[0]["objective_value"]
    )

    print("\n===== COMPARACAO COM REF =====")

    for i in (1, 2):

        n = len(
            ref_signatures
            & set(map(signature, groups[i]))
        )

        s = similarity(
            groups[0], groups[i]
        )

        dz = abs(
            float(runs[i]["objective_value"]) - z0
        )

        print(
            f"{labels[i]} vs REF | "
            f"iguais: {n}/{len(groups[0])} | "
            f"S = {s:.6f} | "
            f"delta FO = {dz:.9f}"
        )

    print(
        f"Entre repeticoes: "
        f"S = {similarity(groups[1], groups[2]):.6f}"
    )

    print("\n===== IDENTIFICADORES DAS CENAS =====")

    for p in products:
        print(f"{ids[p]} = {p}")

    # ========================================================
    # FIGURA - TRES LINHAS
    # ========================================================

    ncols = len(cols)

    fig = plt.figure(
        figsize=(max(13, 1.65 * ncols), 13)
    )

    gs = fig.add_gridspec(
        6, ncols,
        height_ratios=[
            0.22, 1,
            0.22, 1,
            0.22, 1
        ],
        left=0.035,
        right=0.99,
        top=0.985,
        bottom=0.09,
        hspace=0.32,
        wspace=0.12
    )

    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad("#D6D6D6")

    polys = (
        [aoi]
        if aoi.geom_type == "Polygon"
        else list(aoi.geoms)
    )

    for row, run in enumerate(runs):

        # Cabecalho de cada solucao.

        header = fig.add_subplot(
            gs[2 * row, :]
        )

        header.axis("off")

        scenario = (
            "sem perturbação"
            if row == 0
            else f"{mc} ±{amp_label} p.p."
        )

        objective = (
            f"{float(run['objective_value']):.8f}"
            .replace(".", ",")
        )

        heading = (
            f"{reg} | {labels[row]} | "
            f"{scenario} | "
            f"FO = {objective} | "
            f"{run['n_candidate_groups']} candidatos | "
            f"{len(groups[row])} selecionados"
        )

        if row:

            n = len(
                ref_signatures
                & set(map(signature, groups[row]))
            )

            s = similarity(
                groups[0],
                groups[row]
            )

            heading += (
                f" | {n} iguais à REF"
                f" | S = {s:.3f}".replace(".", ",")
            )

        header.text(
            0, 0.4,
            heading,
            fontsize=12,
            weight="bold",
            va="center"
        )

        for col, (day, slots) in enumerate(cols):

            g = slots[row]

            ax = fig.add_subplot(
                gs[2 * row + 1, col]
            )

            ax.set_xlim(extent[:2])
            ax.set_ylim(extent[2:])
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])

            daylabel = "\n".join(
                date(
                    int(d[:4]),
                    int(d[4:6]),
                    int(d[6:])
                ).strftime("%d/%m/%Y")
                for d in day
            )

            # Lacunas: mosaicos nao selecionados.

            if g is None:

                ax.set_facecolor("#F5F5F5")

                for spine in ax.spines.values():

                    spine.set_color("#D0D0D0")
                    spine.set_linestyle("--")

                ax.text(
                    0.5, 0.5, "—",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=20,
                    color="#999999"
                )

                ax.set_title(
                    daylabel,
                    fontsize=9,
                    color="#999999"
                )

                continue

            # Toda a REF em verde.
            # Repeticoes comparadas exclusivamente com REF.

            if row == 0 or signature(g) in ref_signatures:
                color = GREEN

            elif dates(g) in ref_dates:
                color = ORANGE

            else:
                color = BLACK

            ax.set_title(
                daylabel,
                fontsize=10,
                color=color,
                weight="bold"
            )

            ax.imshow(
                compose(g),
                extent=extent,
                cmap=cmap,
                vmin=0,
                vmax=100,
                origin="upper",
                interpolation="nearest"
            )

            # Perimetro vermelho.

            for poly in polys:

                for ring in [
                    poly.exterior,
                    *poly.interiors
                ]:

                    ax.plot(
                        *ring.xy,
                        color=RED,
                        lw=1.0
                    )

            # Identificacao das componentes reais.

            names = sorted(
                g["images"],
                key=lambda p: (
                    p.split("_")[5], p
                )
            )

            scene_label = " / ".join(
                ids[p] for p in names
            )

            q = (
                f"{100 * float(g['quality_factor']):.2f}"
                .replace(".", ",")
            )

            ax.set_xlabel(
                scene_label
                + "\n"
                + r"$Q_j$ = "
                + q + "%",
                fontsize=9,
                color=color,
                labelpad=4
            )

            print(
                f"{labels[row]} | "
                f"{daylabel} | "
                f"{scene_label} | Q = {q}%"
            )

    # ========================================================
    # EXPORTACAO
    # ========================================================

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    dest = out / (
        f"{reg.lower()}_ref_mc_"
        f"{args.atributo}_{amp}"
        f"_rep{reps[0]:02d}_{reps[1]:02d}.png"
    )

    fig.savefig(
        dest,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.08
    )

    plt.close(fig)

    print(f"\n[OK] {dest}")


if __name__ == "__main__":
    main()