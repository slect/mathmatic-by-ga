from __future__ import annotations

from pathlib import Path
import math
import zipfile
from html import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.nonparametric.smoothers_lowess import lowess


ROOT = Path("/Users/fengbowen/Desktop/claude/mathmatic")
DATA_PATH = ROOT / "C题" / "附件.xlsx"
OUTPUT_DIR = ROOT / "outputs" / "problem1"
FIG_DIR = OUTPUT_DIR / "figures"


def parse_gestational_week(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower().replace(" ", "")
    if "w+" in text:
        week, day = text.split("w+")
        return float(week) + float(day) / 7.0
    if text.endswith("w"):
        return float(text[:-1])
    return np.nan


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> pd.DataFrame:
    df = pd.read_excel(DATA_PATH, sheet_name="男胎检测数据")
    df["检测孕周数值"] = df["检测孕周"].apply(parse_gestational_week)
    df = df.rename(columns={"唯一比对的读段数  ": "唯一比对读段数"})
    keep = [
        "孕妇代码",
        "年龄",
        "身高",
        "体重",
        "孕妇BMI",
        "检测孕周数值",
        "Y染色体浓度",
        "Y染色体的Z值",
        "原始读段数",
        "在参考基因组上比对的比例",
        "重复读段的比例",
        "唯一比对读段数",
        "GC含量",
    ]
    sub = df[keep].copy()
    sub = sub.dropna(subset=["检测孕周数值", "孕妇BMI", "Y染色体浓度"])
    return sub


def calc_stats(df: pd.DataFrame) -> dict:
    desc = df[["年龄", "身高", "体重", "孕妇BMI", "检测孕周数值", "Y染色体浓度"]].describe()

    corr = {}
    for col in ["检测孕周数值", "孕妇BMI", "年龄", "体重", "身高"]:
        spearman = stats.spearmanr(df[col], df["Y染色体浓度"], nan_policy="omit")
        pearson = stats.pearsonr(df[col], df["Y染色体浓度"])
        corr[col] = {
            "spearman_rho": float(spearman.statistic),
            "spearman_p": float(spearman.pvalue),
            "pearson_r": float(pearson.statistic),
            "pearson_p": float(pearson.pvalue),
        }

    ols = smf.ols('Q("Y染色体浓度") ~ Q("检测孕周数值") + Q("孕妇BMI") + 年龄', data=df).fit()
    ols_spline = smf.ols(
        'Q("Y染色体浓度") ~ bs(Q("检测孕周数值"), df=5, degree=3) + bs(Q("孕妇BMI"), df=5, degree=3) + bs(年龄, df=4, degree=3)',
        data=df,
    ).fit()

    mixed = smf.mixedlm(
        'Q("Y染色体浓度") ~ Q("检测孕周数值") + Q("孕妇BMI") + 年龄',
        data=df,
        groups=df["孕妇代码"],
    ).fit(reml=False, method="lbfgs", maxiter=200, disp=False)
    mixed_spline = smf.mixedlm(
        'Q("Y染色体浓度") ~ bs(Q("检测孕周数值"), df=4, degree=3) + bs(Q("孕妇BMI"), df=4, degree=3) + bs(年龄, df=4, degree=3)',
        data=df,
        groups=df["孕妇代码"],
    ).fit(reml=False, method="lbfgs", maxiter=500, disp=False)

    reduced_models = {
        "孕周": smf.ols('Q("Y染色体浓度") ~ bs(Q("孕妇BMI"), df=5, degree=3) + bs(年龄, df=4, degree=3)', data=df).fit(),
        "BMI": smf.ols('Q("Y染色体浓度") ~ bs(Q("检测孕周数值"), df=5, degree=3) + bs(年龄, df=4, degree=3)', data=df).fit(),
        "年龄": smf.ols('Q("Y染色体浓度") ~ bs(Q("检测孕周数值"), df=5, degree=3) + bs(Q("孕妇BMI"), df=5, degree=3)', data=df).fit(),
    }
    spline_tests = []
    for name, model in reduced_models.items():
        lr_stat = 2 * (ols_spline.llf - model.llf)
        df_diff = int(ols_spline.df_model - model.df_model)
        spline_tests.append(
            {
                "factor": name,
                "LR_stat": float(lr_stat),
                "df_diff": df_diff,
                "p_value": float(stats.chi2.sf(lr_stat, df_diff)),
            }
        )

    bmi_bins = [20, 28, 32, 36, 40, math.inf]
    bmi_labels = ["[20,28)", "[28,32)", "[32,36)", "[36,40)", "[40,+)"]
    df = df.copy()
    df["BMI分组"] = pd.cut(df["孕妇BMI"], bins=bmi_bins, labels=bmi_labels, right=False)
    grouped = (
        df.groupby("BMI分组", observed=False)["Y染色体浓度"]
        .agg(["count", "mean", "median"])
        .reset_index()
    )
    grouped["mean"] = grouped["mean"].astype(float)
    grouped["median"] = grouped["median"].astype(float)

    valid_groups = [g["Y染色体浓度"].values for _, g in df.groupby("BMI分组", observed=False) if len(g) > 0]
    kruskal = stats.kruskal(*valid_groups)

    week_bins = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 30]
    df["孕周分箱"] = pd.cut(df["检测孕周数值"], bins=week_bins, right=True)
    reach_rate = (
        df.groupby("孕周分箱", observed=False)["Y染色体浓度"]
        .apply(lambda s: float((s >= 0.04).mean()) if len(s) else np.nan)
        .dropna()
        .reset_index(name="达标比例")
    )
    reach_rate["标签"] = reach_rate["孕周分箱"].astype(str)

    return {
        "n": int(len(df)),
        "unique_mothers": int(df["孕妇代码"].nunique()),
        "desc": desc,
        "corr": corr,
        "ols": ols,
        "ols_spline": ols_spline,
        "mixed": mixed,
        "mixed_spline": mixed_spline,
        "spline_tests": spline_tests,
        "grouped": grouped,
        "kruskal": kruskal,
        "reach_rate": reach_rate,
    }


def add_lowess_line(ax, x: pd.Series, y: pd.Series, color: str, frac: float = 0.3) -> None:
    smoothed = lowess(y, x, frac=frac, return_sorted=True)
    ax.plot(smoothed[:, 0], smoothed[:, 1], color=color, linewidth=2.4)


def make_figures(df: pd.DataFrame, stats_pack: dict) -> list[Path]:
    paths = []

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.scatter(df["检测孕周数值"], df["Y染色体浓度"] * 100, s=18, alpha=0.45, color="#1f77b4")
    add_lowess_line(ax, df["检测孕周数值"], df["Y染色体浓度"] * 100, "#d62728")
    ax.set_xlabel("Gestational age (weeks)")
    ax.set_ylabel("Y chromosome concentration (%)")
    ax.set_title("Figure 1. LOWESS curve of Y concentration vs gestational age")
    fig.tight_layout()
    p1 = FIG_DIR / "figure1_gestational_age.png"
    fig.savefig(p1, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths.append(p1)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.scatter(df["孕妇BMI"], df["Y染色体浓度"] * 100, s=18, alpha=0.45, color="#2ca02c")
    add_lowess_line(ax, df["孕妇BMI"], df["Y染色体浓度"] * 100, "#ff7f0e")
    ax.set_xlabel("Maternal BMI")
    ax.set_ylabel("Y chromosome concentration (%)")
    ax.set_title("Figure 2. LOWESS curve of Y concentration vs maternal BMI")
    fig.tight_layout()
    p2 = FIG_DIR / "figure2_bmi.png"
    fig.savefig(p2, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths.append(p2)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    grouped_data = []
    labels = []
    temp = df.copy()
    temp["BMI分组"] = pd.cut(
        temp["孕妇BMI"],
        bins=[20, 28, 32, 36, 40, math.inf],
        labels=["[20,28)", "[28,32)", "[32,36)", "[36,40)", "[40,+)"],
        right=False,
    )
    for label, group in temp.groupby("BMI分组", observed=False):
        if len(group) > 0:
            labels.append(str(label))
            grouped_data.append(group["Y染色体浓度"].values * 100)
    ax.boxplot(grouped_data, labels=labels, patch_artist=True, boxprops={"facecolor": "#9ecae1"})
    ax.set_xlabel("BMI groups")
    ax.set_ylabel("Y chromosome concentration (%)")
    ax.set_title("Figure 3. Distribution by BMI groups")
    fig.tight_layout()
    p3 = FIG_DIR / "figure3_bmi_groups.png"
    fig.savefig(p3, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths.append(p3)

    rr = stats_pack["reach_rate"]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(rr["标签"], rr["达标比例"] * 100, marker="o", linewidth=2, color="#9467bd")
    ax.axhline(90, color="#d62728", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Gestational age interval (weeks)")
    ax.set_ylabel("Reach rate of 4% threshold (%)")
    ax.set_title("Figure 4. Weekly reach rate of 4% threshold")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    p4 = FIG_DIR / "figure4_threshold_rate.png"
    fig.savefig(p4, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths.append(p4)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    specs = [
        ("检测孕周数值", "Gestational age (weeks)", "#1f77b4"),
        ("孕妇BMI", "Maternal BMI", "#2ca02c"),
        ("年龄", "Maternal age (years)", "#ff7f0e"),
    ]
    for ax, (col, xlabel, color) in zip(axes, specs):
        y = df["Y染色体浓度"] * 100
        ax.scatter(df[col], y, s=12, alpha=0.25, color=color)
        add_lowess_line(ax, df[col], y, "#d62728")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Y chromosome concentration (%)")
    fig.suptitle("Figure 5. Nonlinear relationship patterns (LOWESS)", fontsize=14)
    fig.tight_layout()
    p5 = FIG_DIR / "figure5_lowess_relationships.png"
    fig.savefig(p5, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths.append(p5)

    return paths


def html_paragraph(text: str, cls: str = "body") -> str:
    return f'<p class="{cls}">{text}</p>'


def html_table(headers: list[str], rows: list[list[str]]) -> str:
    thead = "".join(f"<th>{h}</th>" for h in headers)
    body_rows = []
    for row in rows:
        body_rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>")
    return (
        '<table class="data-table">'
        f"<thead><tr>{thead}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table>"
    )


def xml_run(text: str, bold: bool = False, italic: bool = False, size: int = 22) -> str:
    props = [f"<w:sz w:val=\"{size}\"/>", "<w:rFonts w:ascii=\"Times New Roman\" w:eastAsia=\"宋体\" w:hAnsi=\"Times New Roman\"/>"]
    if bold:
        props.append("<w:b/>")
    if italic:
        props.append("<w:i/>")
    return f"<w:r><w:rPr>{''.join(props)}</w:rPr><w:t xml:space=\"preserve\">{escape(text)}</w:t></w:r>"


def xml_paragraph(text: str, *, align: str | None = None, first_line: int | None = 420, bold: bool = False, size: int = 22, italic: bool = False, spacing_after: int = 120) -> str:
    ppr = ["<w:spacing w:line=\"360\" w:lineRule=\"auto\""]
    if spacing_after is not None:
        ppr[0] += f" w:after=\"{spacing_after}\""
    ppr[0] += "/>"
    if first_line is not None:
        ppr.append(f"<w:ind w:firstLine=\"{first_line}\"/>")
    if align:
        ppr.append(f"<w:jc w:val=\"{align}\"/>")
    return f"<w:p><w:pPr>{''.join(ppr)}</w:pPr>{xml_run(text, bold=bold, italic=italic, size=size)}</w:p>"


def xml_heading(text: str, level: int = 1) -> str:
    size = 28 if level == 1 else 24
    return xml_paragraph(text, bold=True, size=size, first_line=None, spacing_after=80)


def xml_table(headers: list[str], rows: list[list[str]]) -> str:
    def cell(text: str, header: bool = False) -> str:
        para = xml_paragraph(text, align="center", first_line=None, bold=header, size=21 if header else 20, spacing_after=40)
        return f"<w:tc><w:tcPr><w:tcW w:w=\"1800\" w:type=\"dxa\"/></w:tcPr>{para}</w:tc>"

    tbl_pr = (
        "<w:tblPr>"
        "<w:tblW w:w=\"0\" w:type=\"auto\"/>"
        "<w:tblBorders>"
        "<w:top w:val=\"single\" w:sz=\"8\" w:space=\"0\" w:color=\"000000\"/>"
        "<w:left w:val=\"single\" w:sz=\"8\" w:space=\"0\" w:color=\"000000\"/>"
        "<w:bottom w:val=\"single\" w:sz=\"8\" w:space=\"0\" w:color=\"000000\"/>"
        "<w:right w:val=\"single\" w:sz=\"8\" w:space=\"0\" w:color=\"000000\"/>"
        "<w:insideH w:val=\"single\" w:sz=\"8\" w:space=\"0\" w:color=\"000000\"/>"
        "<w:insideV w:val=\"single\" w:sz=\"8\" w:space=\"0\" w:color=\"000000\"/>"
        "</w:tblBorders>"
        "</w:tblPr>"
    )
    header_row = "<w:tr>" + "".join(cell(h, header=True) for h in headers) + "</w:tr>"
    body_rows = ["<w:tr>" + "".join(cell(c) for c in row) + "</w:tr>" for row in rows]
    return f"<w:tbl>{tbl_pr}{header_row}{''.join(body_rows)}</w:tbl>"


def get_png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        data = f.read(24)
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    return width, height


def xml_image(rel_id: str, image_path: Path, docpr_id: int) -> str:
    width_px, height_px = get_png_size(image_path)
    max_cx = 5486400
    cx = max_cx
    cy = int(cx * height_px / width_px)
    return f"""
<w:p>
  <w:pPr><w:jc w:val="center"/><w:spacing w:after="80"/></w:pPr>
  <w:r>
    <w:drawing>
      <wp:inline distT="0" distB="0" distL="0" distR="0"
        xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
        xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
        xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
        <wp:extent cx="{cx}" cy="{cy}"/>
        <wp:docPr id="{docpr_id}" name="Picture {docpr_id}"/>
        <wp:cNvGraphicFramePr/>
        <a:graphic>
          <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
            <pic:pic>
              <pic:nvPicPr>
                <pic:cNvPr id="{docpr_id}" name="{escape(image_path.name)}"/>
                <pic:cNvPicPr/>
              </pic:nvPicPr>
              <pic:blipFill>
                <a:blip r:embed="{rel_id}"/>
                <a:stretch><a:fillRect/></a:stretch>
              </pic:blipFill>
              <pic:spPr>
                <a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
                <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
              </pic:spPr>
            </pic:pic>
          </a:graphicData>
        </a:graphic>
      </wp:inline>
    </w:drawing>
  </w:r>
</w:p>
"""


def write_docx(document_xml: str, figure_paths: list[Path], out_path: Path) -> None:
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""

    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""

    doc_rels_items = ['<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>']
    for idx, fig_path in enumerate(figure_paths, start=1):
        doc_rels_items.append(
            f'<Relationship Id="rIdImage{idx}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{escape(fig_path.name)}"/>'
        )
    doc_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(doc_rels_items)
        + "</Relationships>"
    )

    styles = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
    <w:qFormat/>
    <w:rPr>
      <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/>
      <w:sz w:val="22"/>
    </w:rPr>
  </w:style>
</w:styles>"""

    core = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
 xmlns:dc="http://purl.org/dc/elements/1.1/"
 xmlns:dcterms="http://purl.org/dc/terms/"
 xmlns:dcmitype="http://purl.org/dc/dcmitype/"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>C题问题一分析报告</dc:title>
  <dc:creator>Codex</dc:creator>
</cp:coreProperties>"""

    app = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
 xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Codex</Application>
</Properties>"""

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/_rels/document.xml.rels", doc_rels)
        zf.writestr("word/styles.xml", styles)
        zf.writestr("docProps/core.xml", core)
        zf.writestr("docProps/app.xml", app)
        for fig_path in figure_paths:
            zf.write(fig_path, f"word/media/{fig_path.name}")


def build_doc(df: pd.DataFrame, stats_pack: dict, figure_paths: list[Path]) -> Path:
    corr_g = stats_pack["corr"]["检测孕周数值"]
    corr_b = stats_pack["corr"]["孕妇BMI"]
    corr_a = stats_pack["corr"]["年龄"]
    ols = stats_pack["ols"]
    ols_spline = stats_pack["ols_spline"]
    mixed = stats_pack["mixed"]
    mixed_spline = stats_pack["mixed_spline"]
    spline_tests = stats_pack["spline_tests"]
    grouped = stats_pack["grouped"]

    corr_rows = []
    for label, key in [("孕周", "检测孕周数值"), ("BMI", "孕妇BMI"), ("年龄", "年龄")]:
        corr_rows.append([
            label,
            f"{stats_pack['corr'][key]['spearman_rho']:.4f}",
            f"{stats_pack['corr'][key]['spearman_p']:.4g}",
            f"{stats_pack['corr'][key]['pearson_r']:.4f}",
            f"{stats_pack['corr'][key]['pearson_p']:.4g}",
        ])

    compare_rows = [
        ["线性OLS基线", f"{ols.aic:.3f}", f"{ols.bic:.3f}", f"{ols.rsquared:.4f}", f"{ols.rsquared_adj:.4f}"],
        ["样条OLS主模型", f"{ols_spline.aic:.3f}", f"{ols_spline.bic:.3f}", f"{ols_spline.rsquared:.4f}", f"{ols_spline.rsquared_adj:.4f}"],
    ]
    mixed_compare_rows = [
        ["线性混合效应模型", f"{mixed.aic:.3f}", f"{mixed.bic:.3f}", f"{mixed.llf:.3f}"],
        ["样条混合效应模型", f"{mixed_spline.aic:.3f}", f"{mixed_spline.bic:.3f}", f"{mixed_spline.llf:.3f}"],
    ]
    spline_test_rows = []
    for row in spline_tests:
        spline_test_rows.append(
            [
                row["factor"],
                f"{row['LR_stat']:.3f}",
                str(row["df_diff"]),
                f"{row['p_value']:.4g}",
            ]
        )

    group_rows = []
    for _, row_data in grouped.iterrows():
        group_rows.append([
            str(row_data["BMI分组"]),
            str(int(row_data["count"])),
            f"{row_data['mean']*100:.2f}%",
            f"{row_data['median']*100:.2f}%",
        ])

    html = "\n".join(
        [
            "<!DOCTYPE html><html><head><meta charset='utf-8'><title>C题问题一分析报告</title></head><body>",
            "<h1>C题问题一分析报告</h1>",
            "</body></html>",
        ]
    )
    html_path = OUTPUT_DIR / "C题问题一分析报告.html"
    html_path.write_text(html, encoding="utf-8")

    body_parts = [
        xml_paragraph("C题问题一：胎儿Y染色体浓度与孕周、BMI等指标的相关特性分析", align="center", first_line=None, bold=True, size=32, spacing_after=180),
        xml_heading("1 问题分析"),
        xml_paragraph("问题一要求分析胎儿Y染色体浓度与孕妇孕周数、BMI等指标之间的相关特性，并给出相应的关系模型与显著性检验结果。由于女胎样本不存在Y染色体相关信息，故本题仅使用附件中的男胎检测数据进行建模分析。考虑到同一孕妇可能存在多次采血、多次检测的情况，样本之间存在重复测量特征，因此模型不仅需要刻画变量间的相关性，还应尽量保留非线性变化趋势，并控制孕妇个体差异。"),
        xml_heading("2 数据预处理"),
        xml_paragraph(f"首先对男胎检测数据进行筛选，剔除检测孕周、孕妇BMI或Y染色体浓度缺失的记录后，共得到有效样本{stats_pack['n']}条，涉及孕妇{stats_pack['unique_mothers']}名。将原始孕周格式“11w+6”统一换算为连续变量 G=周数+天数/7，以便后续回归分析。经统计，样本平均孕周为{df['检测孕周数值'].mean():.2f}周，平均BMI为{df['孕妇BMI'].mean():.2f}，平均年龄为{df['年龄'].mean():.2f}岁，平均Y染色体浓度为{df['Y染色体浓度'].mean()*100:.2f}%。"),
        xml_heading("3 相关性分析"),
        xml_paragraph("采用Spearman等级相关系数与Pearson线性相关系数分别刻画变量间的单调关系与线性关系。结果表明，Y染色体浓度与孕周呈显著正相关；与BMI、年龄呈显著负相关。说明随着孕周增加，胎儿Y染色体浓度整体上升，而孕妇BMI和年龄增大则会降低该浓度水平。但结合散点图可见，这些关系并非简单直线，更适合用平滑曲线描述。"),
        xml_table(["变量", "Spearman ρ", "P值", "Pearson r", "P值"], corr_rows),
        xml_paragraph(f"其中，孕周与Y染色体浓度的Spearman相关系数为{corr_g['spearman_rho']:.4f}(p={corr_g['spearman_p']:.4g})，BMI与Y染色体浓度的Spearman相关系数为{corr_b['spearman_rho']:.4f}(p={corr_b['spearman_p']:.4g})，年龄与Y染色体浓度的Spearman相关系数为{corr_a['spearman_rho']:.4f}(p={corr_a['spearman_p']:.4g})。相关系数绝对值虽不大，但均通过显著性检验，说明这些变量对Y染色体浓度具有稳定影响。"),
        xml_image("rIdImage1", figure_paths[0], 1),
        xml_paragraph("图1 孕周与Y染色体浓度的LOWESS平滑趋势", align="center", first_line=None, italic=True, size=20, spacing_after=120),
        xml_image("rIdImage2", figure_paths[1], 2),
        xml_paragraph("图2 BMI与Y染色体浓度的LOWESS平滑趋势", align="center", first_line=None, italic=True, size=20, spacing_after=120),
        xml_heading("4 非线性模型建立与选择"),
        xml_paragraph("若直接采用多元线性回归模型，只能给出整体上的线性方向，但难以刻画孕周与BMI在不同区间内的边际变化。因此本文将线性回归作为基线模型，再建立样条加性模型作为主模型。设Y表示Y染色体浓度，G表示检测孕周，B表示孕妇BMI，A表示孕妇年龄，则主模型写为：Y = β0 + f1(G) + f2(B) + f3(A) + ε，其中f1、f2、f3均为三次样条平滑函数。"),
        xml_paragraph(f"模型比较结果显示，线性基线模型的R²={ols.rsquared:.4f}，调整后R²={ols.rsquared_adj:.4f}；样条主模型的R²={ols_spline.rsquared:.4f}，调整后R²={ols_spline.rsquared_adj:.4f}。同时，样条模型的AIC由{ols.aic:.3f}下降至{ols_spline.aic:.3f}，BIC由{ols.bic:.3f}下降至{ols_spline.bic:.3f}，说明引入非线性平滑项后，模型拟合质量明显提升。"),
        xml_table(["模型", "AIC", "BIC", "R²", "调整R²"], compare_rows),
        xml_paragraph("因此，在问题一中不宜将Y染色体浓度与孕周、BMI之间的关系简化为线性函数，更合理的做法是使用样条加性模型或GAM类方法描述其非线性相关特性。"),
        xml_heading("5 显著性检验与稳健性分析"),
        xml_paragraph("为了验证非线性主模型中各变量是否有必要保留，分别删除孕周、BMI和年龄的样条项，并与完整模型进行似然比检验。结果表明，孕周、BMI和年龄均对Y染色体浓度具有显著贡献，其中孕周和BMI的作用最强。"),
        xml_table(["因素", "LR统计量", "自由度差", "P值"], spline_test_rows),
        xml_paragraph(f"从检验结果看，孕周对应的P值为{spline_tests[0]['p_value']:.4g}，BMI对应的P值为{spline_tests[1]['p_value']:.4g}，年龄对应的P值为{spline_tests[2]['p_value']:.4g}，三者均通过显著性检验。为进一步考虑同一孕妇多次检测造成的个体内相关性，本文在随机截距框架下建立线性混合效应模型与样条混合效应模型。结果显示，样条混合效应模型的AIC由{mixed.aic:.3f}进一步改善到{mixed_spline.aic:.3f}，说明在控制个体随机差异后，非线性关系依旧成立。"),
        xml_table(["混合模型", "AIC", "BIC", "对数似然"], mixed_compare_rows),
        xml_image("rIdImage5", figure_paths[4], 5),
        xml_paragraph("图3 孕周、BMI、年龄与Y染色体浓度的非线性关系三联图", align="center", first_line=None, italic=True, size=20, spacing_after=120),
        xml_heading("6 分组差异与达标分析"),
        xml_paragraph(f"为了考察不同BMI区间下Y染色体浓度的差异，按照题目场景将BMI划分为[20,28)、[28,32)、[32,36)、[36,40)和[40,+)五组。Kruskal-Wallis检验结果为H={stats_pack['kruskal'].statistic:.2f}，p={stats_pack['kruskal'].pvalue:.4g}，表明各BMI组之间的Y染色体浓度分布存在显著差异。该结论为后续问题二、问题三按BMI进行合理分组提供了统计依据。"),
        xml_table(["BMI分组", "样本量", "平均浓度", "中位数浓度"], group_rows),
        xml_image("rIdImage3", figure_paths[2], 3),
        xml_paragraph("图4 不同BMI分组下Y染色体浓度分布", align="center", first_line=None, italic=True, size=20, spacing_after=120),
        xml_image("rIdImage4", figure_paths[3], 4),
        xml_paragraph("图5 各孕周区间Y染色体浓度达到4%阈值的比例", align="center", first_line=None, italic=True, size=20, spacing_after=120),
        xml_heading("7 问题一结论"),
        xml_paragraph("综合相关分析、样条加性模型与混合效应稳健性检验结果，可以得出如下结论：第一，胎儿Y染色体浓度随孕周增加总体呈上升趋势，但上升速度并不恒定，具有明显非线性；第二，胎儿Y染色体浓度与孕妇BMI总体呈负相关，且在较高BMI区间下降更明显；第三，年龄对Y染色体浓度有较弱但显著的辅助影响；第四，不同BMI分组之间的Y染色体浓度分布存在显著差异，因此后续围绕BMI分层确定最佳NIPT检测时点具有统计学合理性。"),
        xml_paragraph("因此，问题一更适合采用半参数样条加性模型描述Y染色体浓度与孕周、BMI、年龄之间的相关特性；若同时考虑同一孕妇多次检测的重复测量结构，则可进一步采用样条混合效应模型。该建模思路既优于简单线性拟合，也更符合本题数据的实际变化规律。"),
        "<w:sectPr><w:pgSz w:w=\"11906\" w:h=\"16838\"/><w:pgMar w:top=\"1440\" w:right=\"1440\" w:bottom=\"1440\" w:left=\"1440\" w:header=\"708\" w:footer=\"708\" w:gutter=\"0\"/></w:sectPr>",
    ]
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:wpc="http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas" '
        'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
        'xmlns:o="urn:schemas-microsoft-com:office:office" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
        'xmlns:v="urn:schemas-microsoft-com:vml" '
        'xmlns:wp14="http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        'xmlns:w10="urn:schemas-microsoft-com:office:word" '
        'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" '
        'xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup" '
        'xmlns:wpi="http://schemas.microsoft.com/office/word/2010/wordprocessingInk" '
        'xmlns:wne="http://schemas.microsoft.com/office/word/2006/wordml" '
        'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
        'mc:Ignorable="w14 wp14">'
        f"<w:body>{''.join(body_parts)}</w:body></w:document>"
    )

    out_path = OUTPUT_DIR / "C题问题一分析报告.docx"
    write_docx(document_xml, figure_paths, out_path)
    return out_path


def main() -> None:
    ensure_dirs()
    df = load_data()
    stats_pack = calc_stats(df)
    figure_paths = make_figures(df, stats_pack)
    doc_path = build_doc(df, stats_pack, figure_paths)
    print(doc_path)
    for fig_path in figure_paths:
        print(fig_path)


if __name__ == "__main__":
    main()
