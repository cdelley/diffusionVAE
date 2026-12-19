import numpy as np
import pytest

from diffusionVAE import encoding_converters

# Two rows of three spots. The same file is shown in the README.
SPOTS = [
    ["1/1 1A1,1A2", "1/2 1A2,1A10", "1/3 1A1,1A10"],
    ["2/1 1A10,1B1", "2/2 1A1,1B1", "2/3 1A2,1B1"],
]


def quoted(rows):
    return [",".join(f'"{spot}"' for spot in row) for row in rows]


def tab_separated(rows):
    return ["\t".join(row) for row in rows]


@pytest.fixture(
    params=[("csv", quoted), ("tsv", tab_separated), ("csv", tab_separated)],
    ids=["quoted-csv", "tsv", "tab-separated-csv"],
)
def print_file(request, tmp_path):
    extension, write = request.param
    path = tmp_path / f"array.{extension}"
    path.write_text("\n".join(write(SPOTS)) + "\n\n")  # a trailing blank line is fine
    return path


def test_print_file_parsing(print_file):
    enc = encoding_converters.from_scienion_print_file(print_file, scale=2.0)
    # natural order: 1A10 comes after 1A2
    assert enc["str_to_num_convert"] == {"1A1": 0, "1A2": 1, "1A10": 2, "1B1": 3}
    assert enc["numerical_encoding"] == [(0, 1), (1, 2), (0, 2), (2, 3), (0, 3), (1, 3)]
    assert enc["encodings_str"][1] == ("1A2", "1A10")
    # "<row>/<column>": the column is x and the row is y, centred and scaled
    np.testing.assert_allclose(enc["encoding_x_position"], [-2, 0, 2, -2, 0, 2])
    np.testing.assert_allclose(enc["encoding_y_position"], [-1, -1, -1, 1, 1, 1])


def test_file_without_spots_is_an_error(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("\n")
    with pytest.raises(ValueError, match="no spots"):
        encoding_converters.from_scienion_print_file(path)


def test_malformed_spot_is_an_error(tmp_path):
    path = tmp_path / "bad.tsv"
    path.write_text("1/1 1A1,1A2\t1/2 1A2\n")
    with pytest.raises(ValueError, match="line 1"):
        encoding_converters.from_scienion_print_file(path)
