
import os
import re

import numpy as np
from natsort import natsorted

# one spot: '<row>/<column> <tag1>,<tag2>', e.g. '2/50 1A2,1H7'
_SPOT = re.compile(r"^(\d+)/(\d+)\s+([^,\s]+),([^,\s]+)$")


class encoding_converters:
    """Model spatial encodings helper class.

    A utility class for converting spatial encoding print files into structured
    formats for data processing.

    Designed for spatial transcriptomics files, this class translates encoding
    files into formats suitable for analysis.

    Methods
    -------
        from_scienion_print_file: Converts Scienion print files to structured
                                  dictionary format.
    """

    @staticmethod
    def from_scienion_print_file(
        path: str | os.PathLike,
        scale: float = 1,
    ) -> dict:
        """
        Reads a Scienion print file (CSV/TSV) and extracts spatial encoding.

        The file has no header. Each field describes one spot as
        ``"<row>/<column> <tag1>,<tag2>"``, e.g. ``"2/50 1A2,1H7"``. The row becomes the
        y position and the column the x position; both are centred on their mean.
        Fields are either double-quoted (the usual ``.csv`` form, needed because the tag
        pair contains a comma) or separated by tabs; the format is detected line by line,
        whatever the file extension. A ValueError is raised if a field does not match
        this pattern or the file contains no spots. Tags are
        numbered in natural sort order (1A1, 1A2, ..., 1A10), and the columns of the
        count matrix must follow the same order.

        Args:
            path (str or os.PathLike):
                File path to the Scienion print file.
            scale (float):
                distance between adjacent spatial grid points in the same units as
                diffusion constant. For the default diffusion prior this should be around 1

        Returns
        -------
            Dict: A dictionary with spatial encoding data, including:
                - "numerical_encoding" (List[Tuple[int, int]]): Numeric encodings.
                - "encoding_x_position" (np.ndarray): X positions array.
                - "encoding_y_position" (np.ndarray): Y positions array.
                - "encodings_str" (List[Tuple[str, str]]): Original string encodings.
                - "str_to_num_convert" (Dict[str, int]): String to numeric mapping.
        """
        path = os.fspath(path)
        encodings_str = []
        encoding_x = []
        encoding_y = []
        labels = []
        with open(path) as fin:
            for line_number, line in enumerate(fin, start=1):
                line = line.strip()
                if '"' in line:
                    fields = line.split('"')[1::2]  # the double-quoted fields
                else:
                    fields = line.split('\t')
                for field in fields:
                    field = field.strip()
                    if not field:
                        continue
                    match = _SPOT.match(field)
                    if match is None:
                        raise ValueError(
                            f"{path}, line {line_number}: cannot read {field!r} as a spot; "
                            "expected '<row>/<column> <tag1>,<tag2>', with fields "
                            "double-quoted or separated by tabs."
                        )
                    y, x, l1, l2 = match.groups()
                    encoding_x.append(int(x))
                    encoding_y.append(int(y))
                    encodings_str.append((l1, l2))
                    labels.append(l1)
                    labels.append(l2)
        if not encodings_str:
            raise ValueError(f"{path}: no spots found.")

        # use of natsort to get ordering: 1A1, 1A2, ..., 1A10, 1A11
        labels = natsorted(list(set(labels)))
        label_convert = {l: n for (n,l) in enumerate(labels)}
        encodings = []
        for l1, l2 in encodings_str:
            encodings.append((label_convert[l1],label_convert[l2]))
        encoding_x = np.array(encoding_x) - np.mean(encoding_x)
        encoding_y = np.array(encoding_y) - np.mean(encoding_y)

        out_dict = {
            "numerical_encoding": encodings,
            "encoding_x_position": encoding_x * scale,
            "encoding_y_position": encoding_y * scale,
            "encodings_str": encodings_str,
            "str_to_num_convert": label_convert,
        }
        return out_dict
