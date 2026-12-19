"""
Step 2 - Prepare the input document and the human-written reference summary.

Source : FCIT* paper, arXiv:2411.17902v2 (HTML version)
Output : data/doc.txt        -> paper body (Sections I-VI), without abstract, figures,
                                tables, algorithm boxes, footnotes and references
         data/reference.txt  -> the authors' abstract (human-written reference summary)

Usage:
    pip install requests beautifulsoup4
    python prepare_doc.py
"""
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup

URL = "https://arxiv.org/html/2411.17902v2"


def clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    # arXiv HTML expands acronyms twice, e.g. "PRM (PRM)" -> "PRM"
    text = re.sub(r"(\S+(?: \S+)?) \(\1\)", r"\1", text)
    # duplicated cross-references, e.g. "(Alg. 1 Alg. 1)" -> "(Alg. 1)"
    text = re.sub(r"(Alg\. \d+) \1", r"\1", text)
    # LaTeX \text{...} -> plain text inside math
    text = re.sub(r"\\text\{([^}]*)\}", r"\1", text)
    return text.strip()


def main():
    html = requests.get(URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
    soup = BeautifulSoup(html, "html.parser")
    article = soup.find("article")

    # math -> its LaTeX alt text; drop footnotes, figures, tables, algorithm boxes
    for m in article.find_all("math"):
        m.replace_with(m.get("alttext", ""))
    for tag in article.select(".ltx_note, figure, .ltx_float, .ltx_bibliography"):
        tag.decompose()

    abstract = article.select_one(".ltx_abstract")
    abstract_text = clean(re.sub(r"^\s*Abstract", "", abstract.get_text()))

    blocks = []
    for sec in article.select("section.ltx_section"):
        blocks.append(clean(sec.find("h2").get_text(" ")))
        for el in sec.select("h3, h4, .ltx_para"):
            if el.name == "div" and el.find_parent(class_="ltx_para"):
                continue  # nested paragraph, already included by its parent
            txt = clean(el.get_text(" ") if el.name in ("h3", "h4") else el.get_text())
            if txt:
                blocks.append(txt)

    Path("data").mkdir(exist_ok=True)
    Path("data/doc.txt").write_text("\n\n".join(blocks), encoding="utf-8")
    Path("data/reference.txt").write_text(abstract_text, encoding="utf-8")

    print(f"doc.txt       : {len(blocks)} blocks, {sum(len(b) for b in blocks)} chars")
    print(f"reference.txt : {len(abstract_text.split())} words")
    print("\nFirst 3 blocks:")
    for b in blocks[:3]:
        print(" -", b[:90])
    print("\nLast block:\n -", blocks[-1][:90])


if __name__ == "__main__":
    main()
