import os
from functools import reduce
import numpy as np
from matplotlib import pyplot as plt


def mapl(*args, **kvargs):
    return list(map(*args, **kvargs))


def str_replace(string, flags, replacements):
    return reduce(
        (lambda s, fr: s.replace(fr[0], fr[1])), zip(flags, replacements), string
    )


def str_sanitize(string):
    return (
        str_replace(string, ["_", "$", "{", "}", "%"], [" ", "\$", R"\{", R"\}", "\%"])
        if isinstance(string, str)
        else string
    )


def figure_code(fig, savename="random", basepath="", caption="", figwidth=1):
    if savename == "random":
        import uuid

        savename = str(uuid.uuid4())
    savename = basepath + f"{savename}.png"
    plt.tight_layout()
    fig.savefig(savename)
    figcode = R"""
    \begin{center}
        \begin{minipage}{\linewidth}
            \centering
            \includegraphics[width=##figwidth##\textwidth]{##figpath##}
        \end{minipage}
    \end{center}
    """
    figcode = str_replace(
        figcode,
        ["##figpath##", "##caption##", "##figwidth##"],
        [savename, caption, str(figwidth)],
    )
    return figcode


def table_code(df, header_angle=None, fontsize=None, **kvargs):
    df.index.names = mapl(str_sanitize, df.index.names)
    df.columns = mapl(str_sanitize, df.columns)
    if header_angle:
        df.columns = mapl(
            lambda x: "\rot{" + str(header_angle) + "}{" + str(x) + "}", df.columns
        )
    table_code = df.to_latex(escape=False, **kvargs)
    if fontsize:
        table_code = (
            R"\begin{table}[H]"
            + "\n"
            + "\\"
            + fontsize
            + "\n"
            + table_code
            + "\n"
            + R"\end{table}"
        )
    return table_code


def matrix_code(M, prefix=None):
    M = M.copy()
    if len(M.shape) == 1:
        M = np.expand_dims(M, axis=0)
    core = " \\\\\n ".join([" & ".join(map(str, line)) for line in M])
    prefix = "\n " + prefix + " \n" if prefix else "\n"
    return (
        R"\begin{equation*}"
        + prefix
        + R"\begin{pmatrix}"
        + "\n"
        + core
        + "\n"
        + R"\end{pmatrix}"
        + "\n"
        + R"\end{equation*}"
    )


def sectionify(section_name, body, depth=1):
    if depth <= 3:
        return (
            "\\"
            + (depth - 1) * "sub"
            + "section{"
            + str_sanitize(section_name)
            + "} \n"
            + body
            + "\n"
        )
    else:
        return (
            "\\"
            + (depth - 4) * "sub"
            + "paragraph{"
            + str_sanitize(section_name)
            + "} \n"
            + body
            + "\n"
        )


def itemize(l):
    txt = " \n "
    txt += R"\begin{itemize}" + " \n "
    txt += "".join([r"\item " + item + " \n " for item in l])
    txt += R"\end{itemize}" + " \n "
    return txt


def get_template_base(author=None):
    template = R"""
    \documentclass{article}
    \usepackage{graphicx}
    \usepackage{amsmath}
    \usepackage{booktabs}
    %\usepackage{float}
    %\usepackage{longtable}
    %\usepackage{multirow}
    %\usepackage{enumitem}
    \newcommand{\rot[1]}{\rotatebox{#1}}
    \begin{document}
    \author{%%author%%}
    %%TITLE%%
    %%BODY%%
    \end{document}
    """
    template = template.replace("%%author%%", author if author else "")
    return template


def template_insert_title(template, title):
    return template.replace(
        "%%TITLE%%", R"\title{" + str_sanitize(title) + "} \n" + R"\maketitle" + "\n"
    )


def template_insert_body(template, body):
    return template.replace("%%BODY%%", body)


def write_file(string, filename):
    with open(filename, "w") as fout:
        fout.write(string)


def compile_tex(filename, output_directory="", show_pdf=False):
    os.system("pdflatex -output-directory=" + output_directory + " " + filename)
    # os.system("pdflatex " + filename)
    pdf_path = output_directory + filename.split(".")[0] + ".pdf"
    return pdf_path
