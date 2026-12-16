from __future__ import annotations

import copy
import functools
import itertools
from collections.abc import (
    Hashable,
    ItemsView,
    Iterable,
    Iterator,
    KeysView,
    Mapping,
    Sequence,
    ValuesView,
)
from typing import Any, Optional

import numpy
import pandas
import scipy.sparse as spsparse


class SparseColumns(dict):
    """
    A dictionary view over the columns of a `scipy.sparse.csc_matrix`.

    Individual columns are sliced lazily on access so that column renames,
    subsets, reorderings, and bulk sparse operations do not materialize one
    `csc_matrix` per column unless individual columns are requested.
    """

    def __init__(
        self,
        matrix: spsparse.csc_matrix,
        column_indices: Optional[dict[Hashable, int]] = None,
        *,
        is_identity: Optional[bool] = None,
        overrides: Optional[dict[Hashable, Any]] = None,
    ) -> None:
        super().__init__()
        self._matrix = matrix
        if column_indices is None:
            column_indices = {i: i for i in range(matrix.shape[1])}
            if is_identity is None:
                is_identity = True
        self._column_indices = column_indices
        self._is_identity = bool(is_identity) if is_identity is not None else False
        self._overrides = overrides

    def _slice_column(self, idx: int) -> spsparse.csc_matrix:
        start = self._matrix.indptr[idx]
        end = self._matrix.indptr[idx + 1]
        return spsparse.csc_matrix(
            (
                self._matrix.data[start:end],
                self._matrix.indices[start:end],
                numpy.array([0, end - start], dtype=self._matrix.indptr.dtype),
            ),
            shape=(self._matrix.shape[0], 1),
            copy=False,
        )

    def __len__(self) -> int:
        return len(self._column_indices)

    def __iter__(self) -> Iterator[Hashable]:
        return iter(self._column_indices)

    def __reversed__(self) -> Iterator[Hashable]:
        return reversed(self._column_indices)

    def __contains__(self, key: object) -> bool:
        return key in self._column_indices

    def __getitem__(self, key: Hashable) -> Any:
        idx = self._column_indices[key]
        if idx < 0:
            if self._overrides is None:  # pragma: no cover
                raise KeyError(key)
            return self._overrides[key]
        return self._slice_column(idx)

    def __setitem__(self, key: Hashable, value: Any) -> None:
        if self._overrides is None:
            self._overrides = {}
        self._column_indices[key] = -1
        self._overrides[key] = value
        self._is_identity = False

    def __delitem__(self, key: Hashable) -> None:
        idx = self._column_indices.pop(key)
        if idx < 0 and self._overrides is not None:
            del self._overrides[key]
        self._is_identity = False

    def get(self, key: Hashable, default: Any = None) -> Any:
        if key in self._column_indices:
            return self[key]
        return default

    def pop(self, key: Hashable, *args: Any) -> Any:
        if len(args) > 1:
            raise TypeError(f"pop expected at most 2 arguments, got {1 + len(args)}")
        if key in self._column_indices:
            value = self[key]
            del self[key]
            return value
        if args:
            return args[0]
        raise KeyError(key)

    def popitem(self) -> tuple[Hashable, Any]:
        if not self._column_indices:
            raise KeyError("popitem(): dictionary is empty")
        key = next(reversed(self._column_indices))
        return key, self.pop(key)

    def clear(self) -> None:
        self._column_indices.clear()
        if self._overrides is not None:
            self._overrides.clear()
        self._is_identity = False

    def setdefault(self, key: Hashable, default: Any = None) -> Any:
        if key in self._column_indices:
            return self[key]
        self[key] = default
        return default

    def update(self, other: Any = (), /, **kwargs: Any) -> None:
        if isinstance(other, Mapping):
            for key, value in other.items():
                self[key] = value
        elif hasattr(other, "keys"):
            for key in other.keys():
                self[key] = other[key]
        else:
            for key, value in other:
                self[key] = value
        for key, value in kwargs.items():
            self[key] = value

    def keys(self) -> KeysView[Hashable]:  # type: ignore[override]
        return self._column_indices.keys()

    def values(self) -> ValuesView[Any]:  # type: ignore[override]
        return ValuesView(self)

    def items(self) -> ItemsView[Hashable, Any]:  # type: ignore[override]
        return ItemsView(self)

    def __or__(self, other: Any, /) -> dict[Hashable, Any]:  # type: ignore[override]
        if not isinstance(other, Mapping):
            return NotImplemented
        result = dict(self.items())
        result.update(other)
        return result

    def __ror__(self, other: Any, /) -> dict[Hashable, Any]:  # type: ignore[override]
        if not isinstance(other, Mapping):
            return NotImplemented
        result = dict(other.items())
        result.update(self)
        return result

    def __ior__(self, other: Any, /) -> SparseColumns:  # type: ignore[override]
        self.update(other)
        return self

    def copy(self) -> SparseColumns:
        return SparseColumns(
            self._matrix,
            self._column_indices.copy(),
            is_identity=self._is_identity,
            overrides=self._overrides.copy() if self._overrides is not None else None,
        )

    def __copy__(self) -> SparseColumns:
        return self.copy()

    def __deepcopy__(self, memo: Any = None) -> SparseColumns:
        return SparseColumns(
            copy.deepcopy(self._matrix, memo),
            copy.deepcopy(self._column_indices, memo),
            is_identity=self._is_identity,
            overrides=copy.deepcopy(self._overrides, memo),
        )

    def __eq__(self, other: object) -> bool:
        if (
            isinstance(other, SparseColumns)
            and self._matrix is other._matrix
            and self._column_indices == other._column_indices
            and self._overrides == other._overrides
        ):
            return True
        if not isinstance(other, Mapping):
            return NotImplemented
        if len(self) != len(other):
            return False
        for key in self._column_indices:
            if key not in other:
                return False
            lhs = self[key]
            rhs = other[key]
            if lhs is not rhs and bool(lhs != rhs):
                return False
        return True

    def __repr__(self) -> str:
        return f"SparseColumns(shape=({self._matrix.shape[0]}, {len(self)}))"

    def rename_columns(self, name: str, name_format: str) -> SparseColumns:
        """
        Return a new `SparseColumns` with keys formatted using `name_format`.
        """
        column_indices: dict[Hashable, int] = {}
        overrides: Optional[dict[Hashable, Any]] = (
            {} if self._overrides is not None else None
        )
        for subfield, idx in self._column_indices.items():
            if isinstance(subfield, str) and subfield.startswith("__"):
                continue
            new_key = name_format.format(name=name, field=subfield)
            column_indices[new_key] = idx
            if idx < 0 and self._overrides is not None and overrides is not None:
                overrides[new_key] = self._overrides[subfield]
        if overrides is not None and not overrides:
            overrides = None
        return SparseColumns(
            self._matrix,
            column_indices,
            is_identity=self._is_identity
            and overrides is None
            and len(column_indices) == len(self._column_indices),
            overrides=overrides,
        )

    def reorder(self, keys: Sequence[Hashable]) -> SparseColumns:
        """
        Return a new `SparseColumns` with columns ordered according to `keys`.
        """
        column_indices = {key: self._column_indices[key] for key in keys}
        overrides: Optional[dict[Hashable, Any]] = None
        if self._overrides is not None:
            overrides = {
                key: self._overrides[key]
                for key, idx in column_indices.items()
                if idx < 0
            } or None
        return SparseColumns(
            self._matrix,
            column_indices,
            is_identity=False,
            overrides=overrides,
        )

    def scaled(self, scale: float) -> SparseColumns:
        """
        Return a new `SparseColumns` with the underlying matrix scaled by `scale`.
        """
        if scale == 1:
            return self
        overrides = (
            {key: scale * value for key, value in self._overrides.items()}
            if self._overrides is not None
            else None
        )
        return SparseColumns(
            scale * self._matrix,
            self._column_indices.copy(),
            is_identity=self._is_identity,
            overrides=overrides,
        )

    def to_csc_matrix(self) -> spsparse.csc_matrix:
        """
        Materialize the columns represented by this view as a single `csc_matrix`.
        """
        if len(self._column_indices) == 0:
            return spsparse.csc_matrix(
                (self._matrix.shape[0], 0), dtype=self._matrix.dtype
            )
        if self._overrides is None:
            if self._is_identity:
                return self._matrix
            return self._matrix[:, list(self._column_indices.values())]
        return spsparse.hstack(
            [
                self._slice_column(idx) if idx >= 0 else self._overrides[key]
                for key, idx in self._column_indices.items()
            ],
            format="csc",
        )


def multiply_sparse_factors(
    factors: list[dict[str, Any]],
    names: Sequence[str],
    scale: float = 1,
) -> Optional[SparseColumns]:
    """
    Multiply two factor column mappings into a `SparseColumns` instance when
    one of them is a `SparseColumns` without overrides, avoiding per-column
    slicing and scalar multiplication.
    """
    if len(factors) != 2:
        return None
    f0, f1 = factors
    f1_sparse = isinstance(f1, SparseColumns) and f1._overrides is None
    if (
        isinstance(f0, SparseColumns)
        and f0._overrides is None
        and (not f1_sparse or len(f0) >= len(f1))
    ):
        m0 = f0.to_csc_matrix()
        if len(f0) == 0 or len(f1) == 0:
            return SparseColumns(
                spsparse.csc_matrix((m0.shape[0], 0), dtype=m0.dtype),
                {},
                is_identity=True,
            )
        blocks = [
            m0.multiply(scale * col if scale != 1 else col).tocsc()
            for col in f1.values()
        ]
        mat = blocks[0] if len(blocks) == 1 else spsparse.hstack(blocks, format="csc")
        return SparseColumns(
            mat,
            dict(zip(names, range(len(names)))),
            is_identity=True,
        )
    if isinstance(f1, SparseColumns) and f1._overrides is None:
        m1 = f1.to_csc_matrix()
        if len(f0) == 0 or len(f1) == 0:
            return SparseColumns(
                spsparse.csc_matrix((m1.shape[0], 0), dtype=m1.dtype),
                {},
                is_identity=True,
            )
        blocks = [
            m1.multiply(scale * col if scale != 1 else col).tocsc()
            for col in f0.values()
        ]
        mat = blocks[0] if len(blocks) == 1 else spsparse.hstack(blocks, format="csc")
        if len(f0) > 1:
            k, m = len(f0), len(f1)
            perm = numpy.arange(k * m).reshape(k, m).T.ravel()
            mat = mat[:, perm]
        return SparseColumns(
            mat,
            dict(zip(names, range(len(names)))),
            is_identity=True,
        )
    return None


def get_sparse_columns_for_term(
    factors: list[dict[str, Any]],
    scale: float = 1,
) -> dict[str, Any]:
    """
    Assemble sparse column mappings for a single term given its factor column
    mappings and scalar multiplier.
    """
    if (
        len(factors) == 1
        and isinstance(factors[0], SparseColumns)
        and factors[0]._overrides is None
    ):
        return factors[0].scaled(scale)

    names = [
        ":".join(reversed(product)) for product in itertools.product(*reversed(factors))
    ]

    solo_factors: dict[str, Any] = {}
    indices = []
    for i, factor in enumerate(factors):
        if len(factor) == 1:
            solo_factors.update(factor)
            indices.append(i)
    if solo_factors:
        for index in reversed(indices):
            factors.pop(index)
        factors.append(
            {
                ":".join(solo_factors): functools.reduce(
                    spsparse.csc_matrix.multiply, solo_factors.values()
                )
            }
        )

    sparse_out = multiply_sparse_factors(factors, names, scale=scale)
    if sparse_out is not None:
        return sparse_out

    out = {}
    for i, reversed_product in enumerate(
        itertools.product(*(factor.items() for factor in reversed(factors)))
    ):
        col = functools.reduce(
            spsparse.csc_matrix.multiply,
            (p[1] for p in reversed(reversed_product)),
        )
        out[names[i]] = col if scale == 1 else scale * col
    return out


def categorical_encode_series_to_sparse_csc_matrix(
    series: Iterable, levels: Optional[Iterable[str]] = None, drop_first: bool = False
) -> tuple[list, spsparse.csc_matrix]:
    """
    Categorically encode (via dummy encoding) a `series` as a sparse matrix.

    Args:
        series: The iterable which should be sparse encoded.
        levels: The levels for which to generate dummies (if not specified, a
            dummy variable is generated for every level in `series`).
        drop_first: Whether to omit the first column in order to avoid
            structural collinearity.

    Returns:
        A tuple of form `(levels, sparse_matrix)`, where `levels` contains the
        levels that were used to generate dummies, and `sparse_matrix` is the
        sparse (column-major) matrix representation of the series dummy
        encoding.
    """

    series = pandas.Categorical(series, levels)
    levels = list(levels or series.categories)

    if not levels:
        return levels, spsparse.csc_matrix((series.shape[0], 0))

    null_mask = series.codes == -1

    if drop_first:
        series = series.remove_categories(levels[0])
        levels = levels[1:]

    codes = series.codes
    non_null_mask = codes != -1
    indices = numpy.flatnonzero(non_null_mask)
    valid_codes = codes[non_null_mask]
    n_columns = len(levels)

    sparse_matrix = spsparse.csc_matrix(
        (
            numpy.ones(valid_codes.shape[0], dtype=float),  # data
            (indices, valid_codes),  # row  # column
        ),
        shape=(series.shape[0], n_columns),
    )

    if numpy.any(null_mask):
        null_indices = numpy.flatnonzero(null_mask)
        n_null = null_indices.size
        missing_matrix = spsparse.csc_matrix(
            (
                numpy.full(n_null * n_columns, numpy.nan),
                (
                    numpy.tile(null_indices, n_columns),
                    numpy.repeat(numpy.arange(n_columns, dtype=numpy.int32), n_null),
                ),
            ),
            shape=sparse_matrix.shape,
        )
        sparse_matrix += missing_matrix

    return levels, sparse_matrix
