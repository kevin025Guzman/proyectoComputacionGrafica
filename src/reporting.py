"""CSV and multi-sheet Excel report builders for analyzed coffee samples."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO

import pandas as pd
from openpyxl.styles import Font, PatternFill

from src.config import CATEGORIES, CATEGORY_DISPLAY


def build_category_summary(
    grains_df: pd.DataFrame,
    active_column: str = "clasificacion_activa",
) -> pd.DataFrame:
    """Compute counts and percentages per coffee category."""
    total = max(1, len(grains_df))
    counts = grains_df[active_column].value_counts() if not grains_df.empty else pd.Series(dtype=int)

    rows = []
    for cat in CATEGORIES:
        cnt = int(counts.get(cat, 0))
        pct = cnt / total if not grains_df.empty else 0.0
        rows.append(
            {
                "Categoria": CATEGORY_DISPLAY[cat],
                "Codigo": cat,
                "Conteo": cnt,
                "Porcentaje": pct,
                "Es_Defecto": "No" if cat == "bueno" else "Si",
            }
        )
    return pd.DataFrame(rows)


def build_sample_csv_bytes(grains_df: pd.DataFrame) -> bytes:
    """Serialize per-grain classification table as UTF-8 CSV with BOM for Excel compatibility."""
    return grains_df.to_csv(index=False).encode("utf-8-sig")


def build_sample_excel_bytes(
    grains_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    sample_name: str,
    cooperative_name: str,
    px_per_mm: float,
    scale_method: str,
    active_method_label: str,
) -> bytes:
    """Build a styled multi-sheet Excel (.xlsx) report using openpyxl."""
    total_grains = len(grains_df)
    buenos = int((grains_df["clasificacion_activa"] == "bueno").sum()) if total_grains else 0
    defectos = total_grains - buenos
    pct_defectos = (defectos / total_grains) if total_grains else 0.0

    overview_df = pd.DataFrame(
        [
            {"Indicador": "Cooperativa / Beneficio", "Valor": cooperative_name},
            {"Indicador": "Muestra analizada", "Valor": sample_name},
            {"Indicador": "Fecha de analisis", "Valor": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
            {"Indicador": "Metodo de clasificacion activo", "Valor": active_method_label},
            {"Indicador": "Calibracion de escala", "Valor": f"{px_per_mm:.2f} px/mm ({scale_method})"},
            {"Indicador": "Total de granos segmentados", "Valor": total_grains},
            {"Indicador": "Granos buenos", "Valor": buenos},
            {"Indicador": "Granos con defecto", "Valor": defectos},
            {"Indicador": "Porcentaje de defectos", "Valor": f"{pct_defectos * 100:.2f}%"},
        ]
    )

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        overview_df.to_excel(writer, sheet_name="Resumen_Muestra", index=False)
        summary_df.to_excel(writer, sheet_name="Distribucion_Categorias", index=False)
        grains_df.to_excel(writer, sheet_name="Detalle_Granos", index=False)

        header_fill = PatternFill(start_color="166534", end_color="166534", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)

        for sheet_name in ["Resumen_Muestra", "Distribucion_Categorias", "Detalle_Granos"]:
            ws = writer.sheets[sheet_name]
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font

            # Auto-fit column widths with reasonable bounds
            for col in ws.columns:
                max_len = max((len(str(c.value or "")) for c in col), default=10)
                col_letter = col[0].column_letter
                ws.column_dimensions[col_letter].width = min(42, max(12, max_len + 3))

        # Format percentages on Distribucion_Categorias
        ws_dist = writer.sheets["Distribucion_Categorias"]
        for row_idx in range(2, len(summary_df) + 2):
            ws_dist.cell(row=row_idx, column=4).number_format = "0.00%"

    return output.getvalue()
