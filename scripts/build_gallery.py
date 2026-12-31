"""Build a section index of the paper figures and their full-size images."""

from __future__ import annotations

import html
import shutil
import sys
from pathlib import Path

from build_paper import BODY, REPO, SITE, paper_image_numbers
from gallery_meta import CAPTIONS, SECTION_TITLES
from PIL import Image

from dynachaos.pipelines.registry import SECTION_ORDER, SECTION_SPECS

HEADER = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Figure gallery · dynachaos</title>
<style>
@font-face{font-family:Pagella;src:url(fonts/pagella-regular.woff2);font-display:swap}
:root{color-scheme:light dark;--ink:#202526;--paper:#faf9f5;--accent:#10675f;--line:#d3d6d0}
@media(prefers-color-scheme:dark){
  :root{--ink:#edece5;--paper:#181b1b;--accent:#89d4cb;--line:#424949}
}
body{max-width:76rem;margin:auto;padding:clamp(1rem,4vw,3rem);background:var(--paper);
  color:var(--ink);font:1.1rem/1.48 Pagella,Georgia,serif}
a{color:var(--accent);text-underline-offset:.2em}
nav,small,button{font:500 .9rem/1.4 system-ui,sans-serif}
nav{display:flex;justify-content:space-between}
h1,h2{font-weight:400;line-height:1.15;letter-spacing:-.025em;text-wrap:balance}
h1{font-size:clamp(2.5rem,6vw,4.5rem);margin:1em 0 .65em}
h2{font-size:clamp(1.6rem,3vw,2.1rem);margin:0 0 .8em}
section{border-top:1px solid var(--line);padding:1.75rem 0 3rem}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(21rem,100%),1fr));
  gap:2rem 1.6rem}
.card{color:inherit;text-decoration:none;min-width:0}
.card:is(:hover,:focus-visible){color:var(--accent)}
.card:focus-visible{outline:2px solid;outline-offset:5px}
.card img{display:block;width:100%;height:auto;aspect-ratio:3/2;object-fit:contain;
  background:white;outline:1px solid var(--line);margin-bottom:.9rem}
small{display:block;color:var(--accent);margin-bottom:.25rem}
dialog{border:0;background:var(--paper);padding:.5rem;max-width:95vw}
dialog::backdrop{background:#101514dc}
dialog img{display:block;max-width:100%;max-height:80vh}
button{display:block;cursor:pointer;margin:0 0 .5rem auto;padding:.3rem .8rem}
</style>
</head>
<body>
<nav><a href="index.html">← Back to the paper</a>
<a href="https://github.com/openfluids/dynachaos">dynachaos on GitHub</a></nav>
<main><h1>Figure gallery</h1>
<p>Figures are grouped by topic. Numbers refer to the paper.</p>"""

FOOTER = """</main>
<dialog aria-label="Full-size figure">
<form method="dialog"><button autofocus>Close</button></form>
<img alt="">
</dialog>
<script>
const viewer = document.querySelector('dialog');
const image = viewer.querySelector('img');
document.querySelector('main').addEventListener('click', event => {
  const link = event.target.closest('a.card');
  if (!link || !viewer.showModal || event.ctrlKey || event.metaKey ||
      event.altKey || event.shiftKey || event.button !== 0) return;
  event.preventDefault();
  image.src = link.href;
  image.alt = link.querySelector('span').textContent;
  viewer.showModal();
});
viewer.addEventListener('click', event => {
  if (event.target === viewer) viewer.close();
});
</script>
</body></html>
"""


def render_card(section: str, filename: str, number: int | None, force: bool) -> str:
    relative = Path(section) / filename
    source = REPO / "figures" / relative
    caption = html.escape(CAPTIONS[relative.as_posix()])
    full = SITE / "full" / relative
    thumb = SITE / "thumbs" / relative.with_suffix(".webp")
    cached = REPO / "figures" / "thumbs" / relative.with_suffix(".webp")
    shutil.copyfile(source, full)

    # Normal builds write only to site/. Refresh the checked-in previews explicitly.
    if force or not cached.exists() or cached.stat().st_mtime < source.stat().st_mtime:
        with Image.open(source) as image:
            if image.width > 900:
                image = image.resize(
                    (900, int(image.height * 900 / image.width)), Image.Resampling.LANCZOS
                )
            image.save(thumb, "WebP", quality=82, method=6)
        if force:
            cached.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(thumb, cached)
    else:
        shutil.copyfile(cached, thumb)

    with Image.open(thumb) as preview:
        width, height = preview.size
    label = f"<small>Figure {number}</small>" if number else ""
    return (
        f'<a class="card" href="{full.relative_to(SITE).as_posix()}">'
        f'<img src="{thumb.relative_to(SITE).as_posix()}" loading="lazy" '
        f'width="{width}" height="{height}" alt="">'
        f"{label}<span>{caption}</span></a>"
    )


def main() -> int:
    numbers = paper_image_numbers(BODY.read_text(encoding="utf-8"))
    parts = [HEADER]
    for section in SECTION_ORDER:
        for folder in ("full", "thumbs"):
            (SITE / folder / section).mkdir(parents=True, exist_ok=True)
        parts.append(f'<section><h2>{html.escape(SECTION_TITLES[section])}</h2><div class="grid">')
        images = [f for f in SECTION_SPECS[section].output_files if f.endswith(".png")]
        images.sort(key=lambda f: numbers.get((section, Path(f).stem), sys.maxsize))
        for filename in images:
            number = numbers.get((section, Path(filename).stem))
            parts.append(render_card(section, filename, number, "--force" in sys.argv))
        parts.append("</div></section>")
    parts.append(FOOTER)
    (SITE / "gallery.html").write_text("\n".join(parts), encoding="utf-8")
    print(f"Gallery built at {SITE / 'gallery.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
