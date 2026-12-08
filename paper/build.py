"""
论文正文构建脚本：单一源文件 → LaTeX/PDF + Word/PDF。

用法：
    python build.py            # 完整构建（tex + pdf + docx + docx.pdf）
    python build.py --tex-only # 只构建 LaTeX 与 PDF

正文源文件：
    p1_body.md  第 2、3 章（引言与背景、数据预处理与特征工程）
    p2_body.md  第 4 章（可视化设计与系统实现）
    p3_body.md  第 5、6 章 + 参考文献 + 附录

产物：
    paper.md     拼接后的单一正文源文件
    paper.tex    IEEEtran + ctex 的 LaTeX 源文件
    paper.pdf    LaTeX 编译版 PDF
    paper.docx   Word 版（A4 / 小四 / 1.5 倍行距）
    paper_docx.pdf  Word 版导出的 PDF
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = HERE / "figs"
PANDOC = "/opt/anaconda3/bin/pandoc"
TECTONIC = "/opt/homebrew/bin/tectonic"
SOFFICE = "/opt/homebrew/bin/soffice"
TEMPLATE = HERE / "template" / "ieee-cn.tex"

PARTS = ["p1_body.md", "p2_body.md", "p3_body.md"]

# Unicode 上标数字。XeTeX 的拉丁现代字体与 lmmono 都缺这些字形；
# 若把它们划入 CJK 字符类则会以全角渲染，既难看又会撑破表格列宽。
# 因此在交给 pandoc 之前分别转成 LaTeX 的 \textsuperscript 与 HTML 的 <sup>。
_SUP_CHARS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻"
_SUP_RE = re.compile(f"[{_SUP_CHARS}]+")


def _sup_body(chunk: str) -> str:
    out = chunk.replace("⁻", "-")
    for i, ch in enumerate("⁰¹²³⁴⁵⁶⁷⁸⁹"):
        out = out.replace(ch, str(i))
    return out


def sup_to_latex(m: re.Match) -> str:
    return "\\textsuperscript{" + _sup_body(m.group(0)) + "}"


def sup_to_html(m: re.Match) -> str:
    """pandoc 原生上标语法 ^...^（其 docx 输出会生成真正的 vertAlign 上标 run）。"""
    return "^" + _sup_body(m.group(0)) + "^"


# ----------------------------------------------------------------------
# 1. 拼接正文，并把「表 N 标题」独立行改写为 pandoc 表题语法
# ----------------------------------------------------------------------
def build_markdown() -> Path:
    md = "\n\n".join((HERE / p).read_text(encoding="utf-8").rstrip()
                     for p in PARTS)
    md = transform_table_captions(md)
    out = HERE / "paper.md"
    out.write_text(md, encoding="utf-8")
    return out


def write_markdown_variant(base: str, path: Path, repl) -> Path:
    path.write_text(_SUP_RE.sub(repl, base), encoding="utf-8")
    return path


def transform_table_captions(md: str) -> str:
    """把表格上方的独立题注行「表 N 标题」改为表格下方的 pandoc 表题。

    pandoc 的表题语法：表格结束后紧跟一行 `: 标题`。
    这样 LaTeX 端由 \\caption 自动编号（表 1..N），Word 端由 pandoc
    在表格上方生成题注段落，两端编号一致。
    """
    lines = md.split("\n")
    out: list[str] = []
    i = 0
    pat = re.compile(r"^表\s*(\d+)\s+(.+)$")
    while i < len(lines):
        m = pat.match(lines[i].strip())
        # 独立题注行 + 空行 + 表格首行
        if m and i + 2 < len(lines) and lines[i + 1].strip() == "" \
                and lines[i + 2].startswith("|"):
            title = m.group(2).strip()
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            # lines[i:j] 是题注 + 空行 + 表格
            out.extend(lines[i + 2:j])
            out.append(f": {title}")
            i = j
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


# ----------------------------------------------------------------------
# 2. 准备图片
# ----------------------------------------------------------------------
def copy_figs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for p in (ROOT / "out").glob("fig*.png"):
        shutil.copy2(p, OUT_DIR / p.name)


# ----------------------------------------------------------------------
# 3. LaTeX
# ----------------------------------------------------------------------
def build_tex(md: Path) -> Path:
    tex = HERE / "paper.tex"
    cmd = [PANDOC, str(md), "--from", "markdown+pipe_tables+implicit_figures",
           "--to", "latex", "--template", str(TEMPLATE),
           "--resource-path", f"{HERE}:{OUT_DIR}",
           "--wrap", "preserve", "--no-highlight",
           "-o", str(tex)]
    subprocess.run(cmd, check=True)
    postprocess_tex(tex)
    return tex


def postprocess_tex(tex: Path) -> None:
    s = tex.read_text(encoding="utf-8")

    # (a) 章节标题改为无编号星号版：本文字幕里已写死「2 引言与背景」这类编号，
    #     若再让 LaTeX 自动编号会变成「2 2 引言与背景」。
    #     必须覆盖 subsection / subsubsection——漏掉后者会让 IEEEtran 编出「4)」。
    #     ⚠️ 替换串必须带回反斜杠：早先写成 m.group(1) + "*{"，会把 \section 变成
    #        字面文本「section*1 摘要」，全部 73 个标题都失去标题格式。
    s = re.sub(r"\\((?:sub)*section)\{",
               lambda m: "\\" + m.group(1) + "*{", s)

    # (b) 表格列宽自适应：pandoc 生成的 l/l/l 在长中文单元格里会溢出页面，
    #     改为按各列实际内容长度分配的 p{} 宽度。
    s = fix_longtable_widths(s)

    # (c) 参考文献段落改写为 thebibliography 环境，获得规范编号与悬挂缩进
    s = convert_bibliography(s)

    # (d) 图片：去掉 alt= 长文本（会撑爆行宽），统一宽度
    s = re.sub(r"\\includegraphics\[keepaspectratio,alt=\{[^{}]*\}\]",
               r"\\includegraphics[width=0.94\\textwidth,keepaspectratio]", s)
    s = s.replace("\\includegraphics{figs/",
                  "\\includegraphics[width=0.94\\textwidth]{figs/")

    # (e) 代码块用小一号字，避免长命令行超出页面
    #     注意：re.sub 的替换串里 \f 会被当作换页符转义，因此用 lambda 拼接。
    s = re.sub(r"(\\begin\{verbatim\}.*?\\end\{verbatim\})",
               lambda m: "{\\footnotesize " + m.group(1) + "}", s, flags=re.S)

    # (f) pandoc 会把标题/作者包进 LaTeX 双引号（``…''），中文标题不该带引号
    def _unquote(m: re.Match) -> str:
        return (m.group(1) + m.group(2).replace("``", "").replace("''", "")
                + m.group(3))
    s = re.sub(r"(\\(?:title|author)\{)(.*?)(\})", _unquote, s)

    tex.write_text(s, encoding="utf-8")


def _disp_width(text: str) -> int:
    """中文按 2 个宽度单位计，ASCII 按 1 个。"""
    w = 0
    for ch in text:
        w += 2 if ord(ch) > 0x2E80 else 1
    return w


def _plain_text(cell: str) -> str:
    """去掉 LaTeX 命令但保留其参数内容（\texttt{...} 的内容必须参与列宽测量）。"""
    s = re.sub(r"\\[a-zA-Z]+\*?\s*\{([^{}]*)\}", r" \1 ", cell)
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", s)
    s = s.replace("\n", " ")
    return s


def _cell_width(cell: str) -> int:
    """单元格显示宽度。等宽字体的单字符宽度明显大于正文字体，单独放大 1.25 倍。"""
    total = 0
    rest = cell
    for m in re.finditer(r"\\texttt\{([^}]*)\}", cell):
        pre = rest[:m.start()]
        total += _disp_width(_plain_text(pre))
        total += int(_disp_width(m.group(1)) * 1.25)
        rest = rest[m.end():]
    total += _disp_width(_plain_text(rest))
    return total


def fix_longtable_widths(s: str) -> str:
    """把 pandoc 生成的 longtable 列宽统一改为按内容长度分配的 p{} 宽度。

    pandoc 3.x 默认输出 `p{(\\linewidth - 6\\tabcolsep) * \\real{0.25}}` 这类
    calc 表达式，且简单表用 `llll`。前者需要 calc 包，长中文单元格在后者中
    会直接溢出页面。这里统一重写为固定厘米宽度。
    """
    pat = re.compile(
        r"\\begin\{longtable\}\[\]\{@\{(.*?)@\{\}\}\n(.*?)\\end\{longtable\}",
        re.S)

    def repl(m: re.Match) -> str:
        spec, body = m.group(1), m.group(2)
        # 去掉 pandoc 的 minipage 包装：p{} 列本身即可自动换行
        body = re.sub(r"\\begin\{minipage\}\[b\]\{\\linewidth\}\\raggedright\n",
                      "", body)
        body = re.sub(r"\\end\{minipage\}", "", body)

        # 过长的等宽串（如 64 位 SHA-256）改为 \seqsplit，允许在任意字符处换行，
        # 否则会撑破 p{} 列宽。\nolinkurl 不行——它只在 \UrlBreaks 指定的字符处断行。
        # 阈值取 22：列宽按内容比例分配后，23 个字符以上的等宽串在 10pt 下
        # 已超出常见的 4.5cm 列宽（例如 analyze_disagreement.py）。
        has_long_token = False

        def _url(m: re.Match) -> str:
            nonlocal has_long_token
            tok = m.group(1)
            if len(tok) > 22:
                has_long_token = True
                return ("{\\footnotesize\\texttt{\\seqsplit{" + tok + "}}}")
            return m.group(0)
        body = re.sub(r"\\texttt\{([^}]*)\}", _url, body)

        # 从第一条逻辑行推断列数（一个单元格可能跨多行，不能只看单行）
        first_row = re.split(r"\\\\\s*$", body, flags=re.M)[0]
        ncol = first_row.count("&") + 1
        if ncol < 1:
            return m.group(0)

        # 逐行测量各列显示宽度
        rows = re.split(r"\\\\\s*$", body, flags=re.M)
        widths = [8] * ncol
        for row in rows:
            cells = row.split("&")
            if len(cells) != ncol:
                continue
            for k, c in enumerate(cells):
                widths[k] = max(widths[k], _cell_width(c))

        total = sum(widths)
        # A4 去掉 2×2.5cm 边距后正文宽 16cm；每列再扣 2×\tabcolsep 的内边距
        avail = 15.0 - ncol * 0.42
        # 先按内容比例分配，再给每列一个下限；最后若总量超界则整体回缩。
        min_cm = min(2.4, avail / ncol * 0.75)
        cms = [max(min_cm, w / total * avail) for w in widths]
        s = sum(cms)
        if s > avail:
            k = avail / s
            cms = [c * k for c in cms]
        # 含超长等宽串的表改用普通 p{} 列：ragged2e 的 \RaggedRight 会让
        # \seqsplit 的断点失效，导致长串撑破列宽。
        cols = []
        for cm in cms:
            if has_long_token:
                cols.append("p{" + f"{cm:.2f}" + "cm}")
            else:
                cols.append(">{\\RaggedRight\\arraybackslash}p{"
                            + f"{cm:.2f}" + "cm}")
        new_spec = "@{}\n  " + "\n  ".join(cols) + "@{}"
        return ("\\begin{longtable}[]{" + new_spec + "}\n" + body
                + "\\end{longtable}")

    return pat.sub(repl, s)


def convert_bibliography(s: str) -> str:
    """把「参考文献」章节下的 [n] xxx 段落改写为 thebibliography。"""
    m = re.search(r"\\section\*\{参考文献\}\s*\n(.*?)(?=\\section\*\{)", s, re.S)
    if not m:
        return s
    block = m.group(1)
    items = re.findall(r"\[(\d+)\]\s*(.+?)(?=\n\s*\n\[|\Z)", block, re.S)
    if not items:
        return s
    lines = ["\\begin{thebibliography}{99}"]
    for num, text in items:
        clean = " ".join(text.split())
        lines.append(f"\\bibitem{{ref{num}}} {clean}")
    lines.append("\\end{thebibliography}")
    return s[:m.start(1)] + "\n".join(lines) + "\n\n" + s[m.end(1):]


# ----------------------------------------------------------------------
# 4. Word
# ----------------------------------------------------------------------
def ensure_reference_docx() -> Path:
    """生成 pandoc 的 Word 参考模板：A4 / 2.5cm 边距 / 小四宋体 / 1.5 倍行距。"""
    ref = HERE / "template" / "reference.docx"
    ref.parent.mkdir(parents=True, exist_ok=True)
    if not ref.exists():
        with open(ref, "wb") as f:
            subprocess.run([PANDOC, "--print-default-data-file",
                            "reference.docx"], check=True, stdout=f)
    from docx import Document
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt
    from docx.oxml import OxmlElement

    doc = Document(str(ref))
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.5)
        sec.bottom_margin = Cm(2.5)
        sec.left_margin = Cm(2.5)
        sec.right_margin = Cm(2.5)

    normal = doc.styles["Normal"]
    normal.font.size = Pt(12)
    normal.font.name = "Times New Roman"
    rpr = normal.element.get_or_add_rPr()
    rf = rpr.get_or_add_rFonts()
    rf.set(qn("w:eastAsia"), "宋体")
    rf.set(qn("w:ascii"), "Times New Roman")
    rf.set(qn("w:hAnsi"), "Times New Roman")
    pf = normal.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(0)
    pf.first_line_indent = Pt(24)

    for name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
        try:
            st = doc.styles[name]
        except KeyError:
            continue
        st.font.size = Pt(size)
        st.font.bold = True
        srpr = st.element.get_or_add_rPr()
        srf = srpr.get_or_add_rFonts()
        srf.set(qn("w:eastAsia"), "黑体")
        srf.set(qn("w:ascii"), "Times New Roman")
        srf.set(qn("w:hAnsi"), "Times New Roman")
        st.paragraph_format.first_line_indent = Pt(0)

    for cap in ("Image Caption", "Table Caption", "Caption"):
        try:
            st = doc.styles[cap]
        except KeyError:
            continue
        st.font.size = Pt(10.5)
        st.font.name = "Times New Roman"
        crpr = st.element.get_or_add_rPr()
        crf = crpr.get_or_add_rFonts()
        crf.set(qn("w:eastAsia"), "宋体")
        st.paragraph_format.first_line_indent = Pt(0)
        st.paragraph_format.line_spacing = 1.15

    doc.save(str(ref))
    return ref


def build_docx(md: Path) -> Path:
    docx = HERE / "paper.docx"
    ref = ensure_reference_docx()
    cmd = [PANDOC, str(md), "--from", "markdown+pipe_tables+implicit_figures",
           "--to", "docx", "--resource-path", f"{HERE}:{OUT_DIR}",
           "--reference-doc", str(ref),
           "-o", str(docx)]
    subprocess.run(cmd, check=True)
    postprocess_docx(docx)
    return docx


def postprocess_docx(docx: Path) -> None:
    """把 Word 里的英文图表标签换成中文，并设置页面与字体。"""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt
    from docx.oxml import OxmlElement

    doc = Document(str(docx))

    # (a) 图表编号：pandoc 的 docx 输出里题注没有编号前缀，按文档顺序补上
    fig_no = tab_no = 0
    for p in doc.paragraphs:
        st = p.style.name if p.style is not None else ""
        txt = p.text.strip()
        if not txt:
            continue
        if st == "Image Caption":
            fig_no += 1
            p.text = f"图 {fig_no}　{txt}"
        elif st == "Table Caption":
            tab_no += 1
            p.text = f"表 {tab_no}　{txt}"
        else:
            continue
        for r in p.runs:
            r.font.size = Pt(10.5)
            r.font.name = "Times New Roman"
            r.font.bold = False
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # (b) 页面：A4 + 2.5cm 边距
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.5)
        sec.bottom_margin = Cm(2.5)
        sec.left_margin = Cm(2.5)
        sec.right_margin = Cm(2.5)

    # (c) 正文样式：宋体/Times New Roman 小四，1.5 倍行距，首行缩进 2 字符
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    rpr = normal.element.get_or_add_rPr()
    rf = rpr.get_or_add_rFonts()
    rf.set(qn("w:eastAsia"), "宋体")
    rf.set(qn("w:ascii"), "Times New Roman")
    rf.set(qn("w:hAnsi"), "Times New Roman")
    pf = normal.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(0)
    pf.first_line_indent = Pt(24)   # 2 字符 × 小四

    # (d) 一级/二级标题字体
    for name, size in (("Heading 1", 16), ("Heading 2", 14),
                       ("Heading 3", 12)):
        try:
            st = doc.styles[name]
        except KeyError:
            continue
        st.font.size = Pt(size)
        st.font.name = "Times New Roman"
        st.font.bold = True
        st.font.color.rgb = None
        srpr = st.element.get_or_add_rPr()
        srf = srpr.get_or_add_rFonts()
        srf.set(qn("w:eastAsia"), "黑体")
        srf.set(qn("w:ascii"), "Times New Roman")
        srf.set(qn("w:hAnsi"), "Times New Roman")
        st.paragraph_format.line_spacing = 1.5
        st.paragraph_format.space_before = Pt(12)
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.first_line_indent = Pt(0)

    # (e) 表格：固定列宽（按各列实际内容长度按比例分配）+ 单元格不首行缩进
    avail_cm = 16.0
    for t in doc.tables:
        ncol = len(t.columns)
        if ncol == 0:
            continue
        widths = []
        for c in range(ncol):
            w = 6
            for row in t.rows:
                try:
                    w = max(w, _disp_width(row.cells[c].text.strip()))
                except IndexError:
                    pass
            widths.append(w)
        total = sum(widths)
        min_cm = min(2.2, avail_cm / ncol * 0.75)
        cms = [max(min_cm, w / total * avail_cm) for w in widths]
        s = sum(cms)
        if s > avail_cm:
            k = avail_cm / s
            cms = [c * k for c in cms]
        # 固定表格布局，否则 Word 会按内容重新分配列宽
        tblPr = t._tbl.tblPr
        layout = tblPr.find(qn("w:tblLayout"))
        if layout is None:
            layout = OxmlElement("w:tblLayout")
            tblPr.append(layout)
        layout.set(qn("w:type"), "fixed")
        for row in t.rows:
            for c, cell in enumerate(row.cells):
                if c < len(cms):
                    cell.width = Cm(cms[c])
                for p in cell.paragraphs:
                    p.paragraph_format.first_line_indent = Pt(0)
                    p.paragraph_format.line_spacing = 1.15
                    p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.space_after = Pt(1)
                    for r in p.runs:
                        r.font.size = Pt(9.5)

    doc.save(str(docx))


# ----------------------------------------------------------------------
# 5. 编译
# ----------------------------------------------------------------------
def compile_pdf(tex: Path, out_pdf: Path) -> None:
    subprocess.run([TECTONIC, "-X", "compile", str(tex),
                    "--outdir", str(tex.parent)], check=True)


def docx_to_pdf(docx: Path, out_pdf: Path) -> None:
    """Word → PDF。必须在临时目录里转换，否则 soffice 会用同名覆盖 paper.pdf。"""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([SOFFICE, "--headless", "--convert-to", "pdf",
                        "--outdir", tmp, str(docx)], check=True)
        produced = Path(tmp) / (docx.stem + ".pdf")
        if not produced.exists():
            raise RuntimeError(f"soffice 未生成 PDF：{docx}")
        if out_pdf.exists():
            out_pdf.unlink()
        shutil.copy2(produced, out_pdf)


def main() -> None:
    tex_only = "--tex-only" in sys.argv
    md = build_markdown()
    base = md.read_text(encoding="utf-8")
    md_tex = write_markdown_variant(base, HERE / "paper.tex.md", sup_to_latex)
    md_docx = write_markdown_variant(base, HERE / "paper.docx.md", sup_to_html)
    copy_figs()
    tex = build_tex(md_tex)
    compile_pdf(tex, HERE / "paper.pdf")
    print(f"[ok] {tex}  ->  {HERE / 'paper.pdf'}")
    if not tex_only:
        docx = build_docx(md_docx)
        docx_to_pdf(docx, HERE / "paper_docx.pdf")
        print(f"[ok] {docx}  ->  {HERE / 'paper_docx.pdf'}")


if __name__ == "__main__":
    main()
