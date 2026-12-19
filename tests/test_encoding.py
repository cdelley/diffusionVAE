import numpy as np
import pytest

from diffusionVAE import encoding_converters

# Two rows of three spots. The same file is shown in the README.
SPOTS = [
    ["1/1 1A1,1A2", "1/2 1A2,1A10", "1/3 1A1,1A10"],
    ["2/1 1A10,1B1", "2/2 1A1,1B1", "2/3 1A2,1B1"],
]


@pytest.fixture(params=["csv", "tsv"])
def print_file(request, tmp_path):
    if request.param == "csv":
        lines = [",".join(f'"{spot}"' for spot in row) for row in SPOTS]
    else:
        lines = ["\t".join(row) for row in SPOTS]
    path = tmp_path / f"array.{request.param}"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_print_file_parsing(print_file):
    enc = encoding_converters.from_scienion_print_file(print_file, scale=2.0)
    # natural order: 1A10 comes after 1A2
    assert enc["str_to_num_convert"] == {"1A1": 0, "1A2": 1, "1A10": 2, "1B1": 3}
    assert enc["numerical_encoding"] == [(0, 1), (1, 2), (0, 2), (2, 3), (0, 3), (1, 3)]
    assert enc["encodings_str"][1] == ("1A2", "1A10")
    # "<row>/<column>": the column is x and the row is y, centred and scaled
    np.testing.assert_allclose(enc["encoding_x_position"], [-2, 0, 2, -2, 0, 2])
    np.testing.assert_allclose(enc["encoding_y_position"], [-1, -1, -1, 1, 1, 1])
