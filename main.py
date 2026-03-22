
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import xy

import geopandas as gpd
from shapely.geometry import Point

from scipy.spatial import cKDTree
from skimage import exposure, filters, feature, color

import matplotlib.pyplot as plt


EPS = 1e-8


def stretch_percentil(img, p_low=2, p_high=98):
    """
    Normaliza uma banda usando percentis para reduzir efeito de outliers.
    """
    img = img.astype(np.float32)
    low, high = np.percentile(img, [p_low, p_high])
    img = (img - low) / (high - low + EPS)
    return np.clip(img, 0, 1)


def normalizar_rgb(img_rgb):
    """
    Normaliza a imagem RGB e melhora o contraste no canal de brilho.
    """
    img_out = np.zeros_like(img_rgb, dtype=np.float32)

    for i in range(3):
        img_out[..., i] = stretch_percentil(img_rgb[..., i])

    hsv = color.rgb2hsv(img_out)
    hsv[..., 2] = exposure.equalize_adapthist(hsv[..., 2], clip_limit=0.03)
    img_out = color.hsv2rgb(hsv)

    return np.clip(img_out, 0, 1)


def calcular_score_vegetacao(img_rgb):
    """
    Gera um mapa contínuo de resposta de vegetação usando RGB.
    """
    r = img_rgb[..., 0]
    g = img_rgb[..., 1]
    b = img_rgb[..., 2]

    exg = 2.0 * g - r - b
    vari = (g - r) / (g + r - b + EPS)

    hsv = color.rgb2hsv(img_rgb)
    sat = hsv[..., 1]
    val = hsv[..., 2]

    score = (
        0.55 * stretch_percentil(exg) +
        0.30 * stretch_percentil(vari) +
        0.10 * stretch_percentil(sat) +
        0.05 * (1.0 - stretch_percentil(val))
    )

    return np.clip(score, 0, 1)


def reduzir_efeito_sombra(score_map, img_rgb, shadow_thr=0.18, shadow_weight=0.20):
    """
    Reduz a resposta em regiões muito escuras.
    """
    hsv = color.rgb2hsv(img_rgb)
    val = hsv[..., 2]

    mask_shadow = (val < shadow_thr).astype(np.float32)
    score_map = score_map * (1.0 - shadow_weight * mask_shadow)

    return np.clip(score_map, 0, 1)


def pegar_mask_valida_raster(src):
    """
    Usa a máscara nativa do raster para pegar pixels válidos.
    """
    mask = src.dataset_mask()
    return (mask > 0).astype(np.uint8)


def calc_area_pixel_m2(src):
    """
    Calcula área do pixel em metro quadrado (se o CRS for projetado).
    """
    res_x, res_y = src.res

    if src.crs and src.crs.is_projected:
        return abs(res_x * res_y)

    raise ValueError(
        "O raster está em CRS geográfico. Para calcular hectares corretamente, use CRS projetado."
    )


def calc_pixel_size_m(src):
    """
    Aproximação do tamanho do pixel em metros.
    """
    return float(np.sqrt(calc_area_pixel_m2(src)))


def detectar_centros_muda(
    score_map,
    pixel_size_m,
    min_dist_m=1.2,
    thr_rel=0.22,
    thr_abs=0.24,
    sigma_smooth=1.0
):
    """
    Detecta centros das mudas usando máximos locais.
    """
    score_smooth = filters.gaussian(score_map, sigma=sigma_smooth)

    min_dist_px = max(2, int(round(min_dist_m / (pixel_size_m + EPS))))

    coords = feature.peak_local_max(
        score_smooth,
        min_distance=min_dist_px,
        threshold_rel=thr_rel,
        exclude_border=False
    )

    if len(coords) == 0:
        return coords, score_smooth

    valores = np.array([score_smooth[r, c] for r, c in coords])
    coords = coords[valores >= thr_abs]

    return coords, score_smooth


def remover_points_borda(coords, shape_hw, margem_px=20):
    """
    Remove detecções muito próximas da borda da imagem.
    """
    if len(coords) == 0:
        return coords

    h, w = shape_hw
    rows = coords[:, 0]
    cols = coords[:, 1]

    keep = (
        (rows >= margem_px) &
        (rows < h - margem_px) &
        (cols >= margem_px) &
        (cols < w - margem_px)
    )

    return coords[keep]


def coords_para_geoDataFrame(coords, transform, crs):
    """
    Converte coordenadas de pixel para pontos georreferenciados.
    """
    registros = []

    for i, (row, col) in enumerate(coords, start=1):
        x, y = xy(transform, int(row), int(col), offset="center")
        registros.append({
            "id": i,
            "row": int(row),
            "col": int(col),
            "geometry": Point(x, y)
        })

    if len(registros) == 0:
        return gpd.GeoDataFrame(
            {"id": [], "row": [], "col": [], "geometry": []},
            geometry="geometry",
            crs=crs
        )

    return gpd.GeoDataFrame(registros, geometry="geometry", crs=crs)


def calc_stats_vizinho_proximo(gdf_points):
    """
    Calcula média e desvio da distância até o vizinho mais próximo.
    """
    if len(gdf_points) < 2:
        return 0.0, 0.0

    xy_arr = np.array([(geom.x, geom.y) for geom in gdf_points.geometry])
    tree = cKDTree(xy_arr)
    dists, _ = tree.query(xy_arr, k=2)

    nn = dists[:, 1]
    return float(np.mean(nn)), float(np.std(nn))


def calc_indice_homogeneidade(mean_dist, std_dist):
    """
    Índice simples de homogeneidade baseado no coeficiente de variação do espaçamento.
    """
    if mean_dist <= 0:
        return 0.0

    cv = std_dist / (mean_dist + EPS)
    return float(1.0 / (1.0 + cv))


def salvar_gray(path_saida, img):
    plt.imsave(path_saida, img, cmap="gray")


def salvar_rgb(path_saida, img_rgb):
    plt.imsave(path_saida, np.clip(img_rgb, 0, 1))


def salvar_overlay_points(path_saida, img_rgb, coords, titulo="deteccoes"):
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(np.clip(img_rgb, 0, 1))

    if len(coords) > 0:
        ax.scatter(coords[:, 1], coords[:, 0], s=18)

    ax.set_title(titulo)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(path_saida, dpi=200, bbox_inches="tight")
    plt.close(fig)


def salvar_crops_deteccao(folder_saida, img_rgb, coords, crop_size=31, max_items=120):
    """
    Salva recortes das detecções para debug visual.
    """
    folder_saida.mkdir(parents=True, exist_ok=True)

    h, w = img_rgb.shape[:2]
    d = crop_size // 2

    for i, (row, col) in enumerate(coords[:max_items], start=1):
        row = int(row)
        col = int(col)

        r0 = max(0, row - d)
        r1 = min(h, row + d + 1)
        c0 = max(0, col - d)
        c1 = min(w, col + d + 1)

        crop = img_rgb[r0:r1, c0:c1]
        plt.imsave(folder_saida / f"det_{i:03d}.png", np.clip(crop, 0, 1))


def processar_tif(
    tif_path,
    output_dir,
    min_dist_m=1.2,
    thr_rel=0.22,
    thr_abs=0.24,
    sigma_smooth=1.0,
    shadow_thr=0.18,
    shadow_weight=0.20,
    margem_borda_px=20,
    salvar_debug=True,
):
    tif_path = Path(tif_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with rasterio.open(tif_path) as src:
        if src.count < 3:
            raise ValueError("O TIFF precisa ter pelo menos 3 bandas RGB.")

        img_rgb = src.read([1, 2, 3]).transpose(1, 2, 0).astype(np.float32)

        img_rgb = normalizar_rgb(img_rgb)

        mask_valida = pegar_mask_valida_raster(src)

        score_map = calcular_score_vegetacao(img_rgb)
        score_map = reduzir_efeito_sombra(
            score_map,
            img_rgb,
            shadow_thr=shadow_thr,
            shadow_weight=shadow_weight
        )

        score_map = score_map * mask_valida

        area_pixel_m2 = calc_area_pixel_m2(src)
        pixel_size_m = calc_pixel_size_m(src)

        coords, score_smooth = detectar_centros_muda(
            score_map,
            pixel_size_m=pixel_size_m,
            min_dist_m=min_dist_m,
            thr_rel=thr_rel,
            thr_abs=thr_abs,
            sigma_smooth=sigma_smooth
        )

        print(f"[debug] picos antes do corte de borda: {len(coords)}")

        coords = remover_points_borda(
            coords,
            shape_hw=img_rgb.shape[:2],
            margem_px=margem_borda_px
        )

        print(f"[debug] picos depois do corte de borda: {len(coords)}")

        gdf_points = coords_para_geoDataFrame(coords, src.transform, src.crs)

        area_total_m2 = float(abs(src.width * src.height * area_pixel_m2))
        area_total_ha = area_total_m2 / 10000.0

        total_plantas = int(len(gdf_points))
        plantas_por_ha = total_plantas / area_total_ha if area_total_ha > 0 else 0.0

        mean_nn, std_nn = calc_stats_vizinho_proximo(gdf_points)
        indice_homog = calc_indice_homogeneidade(mean_nn, std_nn)

        stem = tif_path.stem
        geojson_saida = output_dir / f"{stem}_detections_points.geojson"
        stats_saida = output_dir / f"{stem}_stats.json"

        gdf_points.to_file(geojson_saida, driver="GeoJSON")

        stats = {
            "arquivo_entrada": str(tif_path),
            "crs": str(src.crs),
            "total_plantas": total_plantas,
            "area_m2": area_total_m2,
            "area_ha": area_total_ha,
            "plantas_por_ha": plantas_por_ha,
            "media_dist_vizinho_m": mean_nn,
            "desvio_dist_vizinho_m": std_nn,
            "indice_homogeneidade": indice_homog,
            "parametros": {
                "min_dist_m": min_dist_m,
                "thr_rel": thr_rel,
                "thr_abs": thr_abs,
                "sigma_smooth": sigma_smooth,
                "shadow_thr": shadow_thr,
                "shadow_weight": shadow_weight,
                "margem_borda_px": margem_borda_px,
            }
        }

        with open(stats_saida, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        if salvar_debug:
            debug_dir = output_dir / "debug"
            debug_dir.mkdir(parents=True, exist_ok=True)

            salvar_rgb(debug_dir / f"{stem}_rgb_norm.png", img_rgb)
            salvar_gray(debug_dir / f"{stem}_mask_valida.png", mask_valida.astype(float))
            salvar_gray(debug_dir / f"{stem}_score_map.png", score_map)
            salvar_gray(debug_dir / f"{stem}_score_smooth.png", score_smooth)
            salvar_overlay_points(debug_dir / f"{stem}_overlay.png", img_rgb, coords, titulo=stem)
            salvar_crops_deteccao(debug_dir / f"{stem}_crops", img_rgb, coords)

        print("-" * 60)
        print(f"arquivo: {tif_path.name}")
        print(f"crs: {src.crs}")
        print(f"plantas detectadas: {total_plantas}")
        print(f"área (ha): {area_total_ha:.4f}")
        print(f"plantas/ha: {plantas_por_ha:.2f}")
        print(f"geojson: {geojson_saida}")
        print(f"stats: {stats_saida}")
        if salvar_debug:
            print(f"debug: {output_dir / 'debug'}")
        print("-" * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=str, help="Caminho do TIFF de entrada")
    parser.add_argument("--output_dir", required=True, type=str, help="Pasta de saída")
    parser.add_argument("--min_dist_m", default=1.2, type=float, help="Distância mínima entre mudas em metros")
    parser.add_argument("--thr_rel", default=0.22, type=float, help="Limiar relativo dos picos")
    parser.add_argument("--thr_abs", default=0.24, type=float, help="Limiar absoluto dos picos")
    parser.add_argument("--sigma_smooth", default=1.0, type=float, help="Sigma da suavização")
    parser.add_argument("--shadow_thr", default=0.18, type=float, help="Limiar para sombra")
    parser.add_argument("--shadow_weight", default=0.20, type=float, help="Peso da penalização de sombra")
    parser.add_argument("--margem_borda_px", default=20, type=int, help="Margem para remover pontos de borda")
    parser.add_argument("--no_debug", action="store_true", help="Não salvar imagens de debug")

    args = parser.parse_args()

    processar_tif(
        tif_path=args.input,
        output_dir=args.output_dir,
        min_dist_m=args.min_dist_m,
        thr_rel=args.thr_rel,
        thr_abs=args.thr_abs,
        sigma_smooth=args.sigma_smooth,
        shadow_thr=args.shadow_thr,
        shadow_weight=args.shadow_weight,
        margem_borda_px=args.margem_borda_px,
        salvar_debug=not args.no_debug,
    )


if __name__ == "__main__":
    main()
