"""Teste da interface com o harness oficial do Streamlit (executado quando o streamlit está instalado)."""
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(not any((ROOT / "models").glob("*.joblib")) and not any((ROOT / "models").glob("*.pt")),
                    reason="nenhum modelo disponível")
def test_app_runs_detection():
    at = st_testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at.run()
    assert not at.exception
    ex = [s for s in at.selectbox if "exemplo" in s.label]
    if not ex or len(ex[0].options) < 2:
        pytest.skip("sem imagens de exemplo")
    ex[0].select(ex[0].options[1]).run()
    at.button[0].click().run()
    assert not at.exception
    assert any("Componentes detectados" in m.value for m in at.markdown)
