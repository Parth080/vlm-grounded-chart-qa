from PIL import Image

from groundedqa.images import dhash, hamming, sha256_file

from conftest import draw_bar_chart


def test_sha256_is_stable_and_content_based(tmp_path):
    a = draw_bar_chart(tmp_path / "a.png", [3, 7, 2])
    b = draw_bar_chart(tmp_path / "b.png", [3, 7, 2])
    c = draw_bar_chart(tmp_path / "c.png", [3, 7, 9])
    assert sha256_file(a) == sha256_file(a) == sha256_file(b)
    assert sha256_file(a) != sha256_file(c)


def test_dhash_survives_resize_and_reencode(tmp_path):
    a = draw_bar_chart(tmp_path / "a.png", [3, 7, 2])
    resized = tmp_path / "a_small.jpg"
    with Image.open(a) as im:
        im.resize((240, 180)).save(resized, quality=85)
    assert sha256_file(a) != sha256_file(resized)
    assert hamming(dhash(a, 16), dhash(resized, 16)) <= 6


def test_dhash_separates_different_charts(tmp_path):
    a = draw_bar_chart(tmp_path / "a.png", [3, 7, 2])
    b = draw_bar_chart(tmp_path / "b.png", [9, 1, 8, 4])
    assert hamming(dhash(a, 16), dhash(b, 16)) > 6
