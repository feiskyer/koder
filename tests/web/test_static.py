"""The built browser client ships inside the package."""

import re

from koder_agent.web.server import STATIC_DIR


def test_the_built_client_is_complete():
    index = (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    referenced = re.findall(r'(?:src|href)="/(assets/[^"]+)"', index)

    assert referenced, "index.html references no built assets"
    missing = [name for name in referenced if not (STATIC_DIR / name).is_file()]
    assert missing == [], f"rebuild the client (npm --prefix webui run build): {missing}"


def test_the_built_client_ships_curated_light_and_dark_themes():
    index = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert "koder.themeConfig" in index
    assert "dataset.palette" in index

    css_files = sorted((STATIC_DIR / "assets").glob("*.css"))
    css = "\n".join(path.read_text(encoding="utf-8") for path in css_files)
    for palette in (
        "paper",
        "claude-light",
        "cursor-light",
        "github-light",
        "catppuccin-latte",
        "tokyo-night-day",
        "rose-pine-dawn",
        "solarized-light",
        "gruvbox-light",
        "lacquer",
        "claude-dark",
        "cursor-dark",
        "github-dark",
        "catppuccin-mocha",
        "tokyo-night",
        "nord",
        "gruvbox-dark",
        "dracula",
    ):
        assert f'data-palette="{palette}"' in css or f"data-palette={palette}" in css, palette
