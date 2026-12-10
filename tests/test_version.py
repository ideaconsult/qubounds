from importlib.metadata import version

import qubounds


def test_version_matches_installed_distribution():
    assert qubounds.__version__ == version("qubounds")
