"""Save tables and figures so that the LaTeX report includes generated files, never typed numbers."""

import matplotlib.pyplot as plt
import pandas as pd

from .config import FIGURES, TABLES


def save_table(df: pd.DataFrame, name: str, caption: str, float_format: str = "%.3f",
               index: bool = False) -> pd.DataFrame:
    """Write tables/<name>.csv (full precision) and tables/<name>.tex (booktabs, rounded)."""
    TABLES.mkdir(exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=index)
    latex = df.to_latex(index=index, float_format=lambda x: float_format % x, escape=True, na_rep="--",
                        caption=escape_caption(caption), label=f"tab:{name}", position="htbp")
    (TABLES / f"{name}.tex").write_text(fit_width(latex))
    return df


def escape_caption(text: str) -> str:
    """pandas escapes table cells but not the caption; escape LaTeX specials that occur in ours."""
    for ch in "%_&#$":
        text = text.replace("\\" + ch, ch).replace(ch, "\\" + ch)
    return text


def fit_width(latex: str) -> str:
    """Centre the table and shrink its tabular to the text width only when it is wider."""
    if "adjustbox" in latex:
        return latex
    latex = latex.replace("\\begin{table}[htbp]", "\\begin{table}[htbp]\n\\centering\\small", 1)
    latex = latex.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\linewidth}\n\\begin{tabular}", 1)
    return latex.replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}", 1)


def save_figure(fig: plt.Figure, name: str) -> None:
    """Write figures/<name>.pdf (for LaTeX) and figures/<name>.png (for quick viewing)."""
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", dpi=150)
