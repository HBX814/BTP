import src.extraction
import src.features


def test_packages_importable():
    assert src.extraction is not None
    assert src.features is not None
