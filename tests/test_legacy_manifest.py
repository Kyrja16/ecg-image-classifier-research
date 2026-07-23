from scripts.rebuild_legacy_manifest import source_from_filename


def test_recovered_filename_sources():
    assert source_from_filename("5.png") == ("ptbxl", "5")
    assert source_from_filename("chapman_JS00001.png") == ("chapman", "JS00001")
    assert source_from_filename("physionet2020_A0001.png") == (
        "physionet2020",
        "A0001",
    )

