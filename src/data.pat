"""patlearn.data: samples and targets from std.dataframe frames, and
per-feature results back as frames."""

from std.dataframe import DataFrame, Column
from base import zeros, zeros2

def from_frame(df: DataFrame, cols: list[str]) -> ndarray[float, 2] throws ValueError:
    """The samples x features matrix of numeric columns.

    df: the frame.
    cols: the feature columns.
    returns: the matrix.
    throws ValueError: a missing or non-numeric column.
    """
    var out = zeros2(df.height, cols.len())
    for j in range(cols.len()):
        match df.column(cols[j]):
            case Some(c):
                var v = c.floats()
                for i in range(df.height):
                    out[i, j] = v[i]
            case None:
                raise ValueError("from_frame: no column " + cols[j])
    return out

def target(df: DataFrame, col: str) -> ndarray[float, 1] throws ValueError:
    """A numeric column as targets.

    df: the frame.
    col: the column.
    returns: the vector.
    throws ValueError: a missing or non-numeric column.
    """
    match df.column(col):
        case Some(c):
            var v = c.floats()
            var out = zeros(v.len())
            for i in range(v.len()):
                out[i] = v[i]
            return out
        case None:
            raise ValueError("target: no column " + col)

def labels(df: DataFrame, col: str) -> list[str] throws ValueError:
    """A column's cells as text labels (for preprocessing.LabelEncoder).

    df: the frame.
    col: the column.
    returns: the labels.
    throws ValueError: a missing column.
    """
    match df.column(col):
        case Some(c):
            return c.texts()
        case None:
            raise ValueError("labels: no column " + col)

def feature_frame(names: list[str], values: list[float], name: str = "importance") -> DataFrame:
    """Per-feature values as a frame (feature, value), the largest
    absolute value first (a coefficient or an importance table).

    names: the features.
    values: one value per feature.
    name: the value column's name.
    returns: the frame.
    """
    var idx: list[int] = []
    for i in range(values.len()):
        idx.append(i)
    # a stable insertion sort by decreasing |value|
    for a in range(1, idx.len()):
        var t = idx[a]
        var b = a
        while b > 0 and fabs(values[idx[b - 1]]) < fabs(values[t]):
            idx[b] = idx[b - 1]
            b -= 1
        idx[b] = t
    var fs: list[str] = []
    var vs: list[float] = []
    for i in idx:
        fs.append(names[i])
        vs.append(values[i])
    var n = vs.len()
    return DataFrame(
        ["feature", name],
        [Column("str", [], [], fs, []), Column("float", [], vs, [], [])],
        n,
    )
