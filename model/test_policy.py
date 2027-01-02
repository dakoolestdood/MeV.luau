from policy import load_boundaries

def test_boundaries_load_from_repository(monkeypatch):
    monkeypatch.delenv("MEV_BOUNDARIES_FILE", raising=False)
    text = load_boundaries()
    assert "owner-defined boundaries" in text.lower()
    assert "ignore" in text.lower() or "override" in text.lower()
