"""Check the development install before quantizer tests are available."""

from importlib.metadata import metadata


def test_dev_extra() -> None:
    """Verify that the installed distribution advertises the extra used by CI."""
    package = metadata("zero-fsq")
    assert "dev" in package.get_all("Provides-Extra", [])
