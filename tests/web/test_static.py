"""The built browser client ships inside the package."""

import re

from koder_agent.web.server import STATIC_DIR


def test_the_built_client_is_complete():
    index = (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    referenced = re.findall(r'(?:src|href)="/(assets/[^"]+)"', index)

    assert referenced, "index.html references no built assets"
    missing = [name for name in referenced if not (STATIC_DIR / name).is_file()]
    assert missing == [], f"rebuild the client (npm --prefix webui run build): {missing}"
