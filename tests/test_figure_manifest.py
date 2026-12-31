"""Check the published figures and caches against the pipeline registry."""

import re
from pathlib import Path

import pytest

from dynachaos.pipelines.registry import SECTION_SPECS
from dynachaos.pipelines.runner import validate_section_cache, validate_section_outputs

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("section", SECTION_SPECS)
def test_published_artifacts(section):
    spec = SECTION_SPECS[section]
    for name in set(spec.cache_files) | set(spec.output_files):
        if name.endswith(".npz"):
            assert spec.required_npz_keys(name), name
    validate_section_cache(section, output_root=ROOT / "figures")
    validate_section_outputs(section, output_root=ROOT / "figures")


def test_paper_and_gallery_figures():
    body = (ROOT / "web" / "paper-body.html").read_text(encoding="utf-8")
    cited = set(re.findall(r'<img[^>]*src="(?:figures/)?([^"]+\.png)"', body))
    gallery = {
        f"{section}/{name}"
        for section, spec in SECTION_SPECS.items()
        for name in spec.output_files
        if name.endswith(".png")
    }
    gallery_only = {"sec04_doubling/map_IV_attractors.png", "sec11_diagnostics/agreement_roc.png"}
    assert cited == gallery - gallery_only
