"""Download DM Sans TTF fonts (variable + static weight instances) and register with Matplotlib."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Iterable

from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from matplotlib import font_manager

PAPER_ROOT = Path(__file__).resolve().parents[1]
FONTS_DIR = PAPER_ROOT / "assets" / "fonts"

_BASE_URLS = {
    "DMSans[opsz,wght].ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/dmsans/DMSans%5Bopsz%2Cwght%5D.ttf",
    "DMSans-Italic[opsz,wght].ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/dmsans/DMSans-Italic%5Bopsz%2Cwght%5D.ttf",
}
_STATIC_WEIGHTS = {
    "DMSans-Regular.ttf": 400,
    "DMSans-Medium.ttf": 500,
    "DMSans-SemiBold.ttf": 600,
    "DMSans-Bold.ttf": 700,
}


def _download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "FlashCellGemma/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def ensure_dm_sans_fonts(fonts_dir: Path = FONTS_DIR) -> list[Path]:
    """Ensure local DM Sans variable and static weight TTFs exist."""
    fonts_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in _BASE_URLS.items():
        dest = fonts_dir / fname
        if not dest.exists() or dest.stat().st_size < 10_000:
            _download_file(url, dest)

    var_path = fonts_dir / "DMSans[opsz,wght].ttf"
    for static_name, wght in _STATIC_WEIGHTS.items():
        dest = fonts_dir / static_name
        if not dest.exists() or dest.stat().st_size < 10_000:
            vf = TTFont(str(var_path))
            inst = instantiateVariableFont(vf, {"wght": wght, "opsz": 14})
            inst.save(str(dest))
            inst.close()
            vf.close()

    var_it_path = fonts_dir / "DMSans-Italic[opsz,wght].ttf"
    for it_name, it_wght in (("DMSans-Italic.ttf", 400), ("DMSans-BoldItalic.ttf", 700)):
        it_dest = fonts_dir / it_name
        if not it_dest.exists() or it_dest.stat().st_size < 10_000:
            vf = TTFont(str(var_it_path))
            inst = instantiateVariableFont(vf, {"wght": it_wght, "opsz": 14})
            inst.save(str(it_dest))
            inst.close()
            vf.close()

    return sorted(
        p for p in fonts_dir.glob("*.ttf") if not p.name.endswith("[opsz,wght].ttf")
    )


def register_dm_sans_matplotlib(fonts_dir: Path = FONTS_DIR) -> list[Path]:
    """Download/instantiate DM Sans TTFs and register them with Matplotlib."""
    paths: Iterable[Path] = ensure_dm_sans_fonts(fonts_dir)
    paths_list = list(paths)
    for p in paths_list:
        font_manager.fontManager.addfont(str(p))
    return paths_list


if __name__ == "__main__":
    ttf_paths = register_dm_sans_matplotlib()
    resolved = font_manager.findfont("DM Sans", fallback_to_default=False)
    resolved_bold = font_manager.findfont(
        font_manager.FontProperties(family="DM Sans", weight="bold"),
        fallback_to_default=False,
    )
    print(f"Registered {len(ttf_paths)} static DM Sans TTF files in {FONTS_DIR}")
    for p in ttf_paths:
        print(f"  - {p.name} ({p.stat().st_size} bytes)")
    print(f"Matplotlib DM Sans regular -> {resolved}")
    print(f"Matplotlib DM Sans bold    -> {resolved_bold}")
