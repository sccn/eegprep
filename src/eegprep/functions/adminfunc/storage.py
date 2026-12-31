"""Python-native storage helpers for EEGLAB-style large datasets."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import shutil
import tempfile
from typing import Any
import weakref

import numpy as np

from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS

FDT_DTYPE = np.dtype("<f4")


class _BackingFile:
    """Reference-counted backing path shared by copy-on-write handles."""

    def __init__(self, path: Path, *, temporary: bool = False) -> None:
        self.path = path
        self.temporary = temporary
        self.references = 0
        self.pending_delete = False

    def acquire(self) -> None:
        self.references += 1

    def release(self) -> None:
        self.references -= 1
        if self.references == 0 and self.temporary:
            self.pending_delete = True
            _unlink_temporary(self.path)


class MemmapData:
    """NumPy-compatible handle for channel-major EEG data stored on disk.

    Indexing uses the logical EEG shape and ordinary zero-based NumPy rules.
    Out-of-range indices raise, and assigning an empty array does not delete.
    ``matlab_assign`` and ``delete`` implement EEGLAB ``@mmo`` subscript
    behaviour: growth, empty-assignment deletion, and ``find`` on logical
    masks. ``transposed=True`` maps EEGLAB ``.dat``-style storage whose
    physical axes are ``(samples, trials, channels)`` without exposing that
    layout to callers. Explicit and deep copies share the backing file until a
    copy is mutated, at which point that handle gets a private temporary file.
    """

    __array_priority__ = 1000

    def __init__(
        self,
        filename: str | Path,
        shape: tuple[int, ...],
        *,
        dtype: np.dtype | str = FDT_DTYPE,
        mode: str = "r+",
        order: str = "F",
        transposed: bool = False,
        temporary: bool = False,
        debug: bool = False,
        _backing: _BackingFile | None = None,
    ) -> None:
        self._shape = tuple(int(item) for item in shape)
        if not self._shape or any(item <= 0 for item in self._shape):
            raise ValueError("Memory-mapped data dimensions must be positive")
        self._dtype = np.dtype(dtype)
        if mode not in {"r", "r+", "c"}:
            raise ValueError("MemmapData mode must be 'r', 'r+', or 'c'")
        if order not in {"C", "F"}:
            raise ValueError("MemmapData order must be 'C' or 'F'")
        self.mode = mode
        self.order = order
        self.transposed = bool(transposed)
        if self.transposed and len(self._shape) not in {2, 3}:
            raise ValueError("Transposed storage requires a two- or three-dimensional shape")
        self.debug = bool(debug)
        self.type = "mmo"
        self._backing = _backing or _BackingFile(Path(filename), temporary=temporary)
        self._backing.acquire()
        self._released = False
        self._array: np.memmap | None = None
        self._validate_backing_file()

    @classmethod
    def empty(
        cls,
        shape: tuple[int, ...],
        *,
        filename: str | Path | None = None,
        dtype: np.dtype | str = FDT_DTYPE,
        order: str = "F",
        transposed: bool = False,
        temporary: bool | None = None,
        fill_value: float = 0.0,
    ) -> "MemmapData":
        """Create a writable disk-backed array initialized to ``fill_value``."""
        normalized_shape = tuple(int(item) for item in shape)
        if not normalized_shape or any(item <= 0 for item in normalized_shape):
            raise ValueError("Memory-mapped data dimensions must be positive")
        if transposed and len(normalized_shape) not in {2, 3}:
            raise ValueError("Transposed storage requires a two- or three-dimensional shape")
        path, owns_file = _output_mapping_path(filename)
        if temporary is None:
            temporary = owns_file
        physical_shape = _physical_shape(normalized_shape, transposed)
        mapped = np.memmap(path, dtype=np.dtype(dtype), mode="w+", shape=physical_shape, order=order)
        mapped[...] = fill_value
        mapped.flush()
        mmap_handle = getattr(mapped, "_mmap", None)
        del mapped
        if mmap_handle is not None:
            mmap_handle.close()
        return cls(
            path,
            normalized_shape,
            dtype=dtype,
            mode="r+",
            order=order,
            transposed=transposed,
            temporary=bool(temporary),
        )

    @classmethod
    def from_array(
        cls,
        data: Any,
        *,
        filename: str | Path | None = None,
        dtype: np.dtype | str = FDT_DTYPE,
        order: str = "F",
        transposed: bool = False,
        temporary: bool | None = None,
    ) -> "MemmapData":
        """Write an array to disk and return a logical memory-mapped view."""
        array = np.asarray(data, dtype=np.dtype(dtype))
        if array.ndim == 0 or any(item <= 0 for item in array.shape):
            raise ValueError("Memory-mapped data must have positive dimensions")
        output = cls.empty(
            tuple(array.shape),
            filename=filename,
            dtype=dtype,
            order=order,
            transposed=transposed,
            temporary=temporary,
        )
        output._memmap()[...] = array
        output.flush()
        return output

    @property
    def filename(self) -> str:
        """Return the backing file path as a string."""
        return str(self.path)

    @property
    def path(self) -> Path:
        """Return the backing file path."""
        return self._backing.path

    @property
    def dataFile(self) -> str:
        """Return the backing path using EEGLAB's ``mmo`` field name."""
        return self.filename

    @property
    def dimensions(self) -> tuple[int, ...]:
        """Return the logical dimensions using EEGLAB's ``mmo`` field name."""
        return self.shape

    @property
    def writable(self) -> bool:
        """Return whether writes are permitted for this handle."""
        return self.mode != "r"

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the EEG-shaped array dimensions."""
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        """Return the backing file dtype."""
        return self._dtype

    @property
    def ndim(self) -> int:
        """Return the number of EEG data dimensions."""
        return len(self._shape)

    @property
    def size(self) -> int:
        """Return the total sample count."""
        return int(np.prod(self._shape))

    @property
    def T(self) -> np.ndarray:
        """Return a transposed array view."""
        return self._memmap().T

    def flush(self) -> None:
        """Flush pending writes to the backing file."""
        self._memmap()
        if self._array is not None:
            self._array.flush()

    def close(self) -> None:
        """Flush and release the backing memory map handle."""
        array = self._array
        if array is None:
            return
        self._array = None
        array.flush()
        # Do not close ``array._mmap`` directly: NumPy slices can retain views
        # of this map after the handle object is replaced inside an EEG dict.
        # Releasing our reference lets NumPy close the OS map once every view
        # is gone and avoids invalidating those still-live arrays.

    def close_file(self) -> None:
        """Close the OS mapping so the sidecar can be replaced.

        The ndarray owns the buffer. Closing the mmap while that export is
        still alive leaves the Windows file lock until a later collection.
        Drop the array first, then close the handle.
        """
        array = self._array
        self._array = None
        if array is None:
            return
        array.flush()
        handle = getattr(array, "_mmap", None)
        del array
        if handle is not None and not getattr(handle, "closed", True):
            handle.close()

    def copy(self, order: str = "C") -> np.ndarray:
        """Return an in-memory copy of the mapped data."""
        return np.array(self._memmap(), copy=True, order=order)

    def mapped_copy(self) -> "MemmapData":
        """Return an independent writable disk-backed copy."""
        copied = self.__copy__()
        copied._detach_for_write()
        return copied

    def resize(self, shape: tuple[int, ...], *, fill_value: float = 0.0) -> None:
        """Resize this mapping, retaining the overlapping logical data region.

        Resizing writes a private replacement sidecar. The original sidecar is
        never resized underneath another handle.
        """
        new_shape = tuple(int(item) for item in shape)
        if not new_shape or any(item <= 0 for item in new_shape):
            raise ValueError("Memory-mapped data dimensions must be positive")
        if len(new_shape) != self.ndim:
            raise ValueError("Resizing cannot change the number of dimensions")
        if self.transposed and len(new_shape) not in {2, 3}:
            raise ValueError("Transposed storage requires a two- or three-dimensional shape")
        replacement = MemmapData.empty(
            new_shape,
            dtype=self.dtype,
            order=self.order,
            transposed=self.transposed,
            fill_value=fill_value,
        )
        common_region = tuple(slice(0, min(self.shape[axis], new_shape[axis])) for axis in range(self.ndim))
        replacement[common_region] = self[common_region]
        self._adopt(replacement)

    def delete(self, indices: Any, *, axis: int | None = None) -> None:
        """Delete logical indices and replace the sidecar with the smaller data.

        ``axis=None`` follows column-major linear deletion. Matrix results
        become row vectors, while column-vector inputs remain columns. Deletion
        along ``axis`` addresses that axis of the full array and does not fold
        trailing dimensions. A boolean mask is converted with ``find`` first:
        only ``True`` positions are removed, and an all-false mask is a no-op.
        """
        if axis is None:
            self._delete_at((indices,))
            return
        normalized_axis = int(axis)
        if normalized_axis < -self.ndim or normalized_axis >= self.ndim:
            raise ValueError(f"axis {normalized_axis} is out of bounds for array of dimension {self.ndim}")
        if normalized_axis < 0:
            normalized_axis += self.ndim
        key = [slice(None)] * self.ndim
        key[normalized_axis] = indices
        self._delete_at(tuple(key))

    def change_file(self, filename: str | Path, *, writable: bool = False) -> None:
        """Move a private mapping, or copy a shared mapping, to ``filename``."""
        target = Path(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.flush()
        source = self.path
        shared = self._backing.references > 1
        array = self._array
        self._array = None
        if array is not None and not shared:
            _close_memmap(array)
        if shared:
            shutil.copyfile(source, target)
        else:
            self._backing.temporary = False
            shutil.move(source, target)
        self._replace_backing(_BackingFile(target), mode="r+" if writable else "r")
        del array

    def reshape(self, *shape: Any, **kwargs: Any) -> np.ndarray:
        """Return a reshaped view using NumPy's reshape semantics."""
        return self._memmap().reshape(*shape, **kwargs)

    def astype(self, *args: Any, **kwargs: Any) -> np.ndarray:
        """Return a typed array using NumPy's astype semantics."""
        return self._memmap().astype(*args, **kwargs)

    def sum(self, *args: Any, **kwargs: Any) -> Any:
        """Return NumPy's sum over the mapped data."""
        return self._memmap().sum(*args, **kwargs)

    def mean(self, *args: Any, **kwargs: Any) -> Any:
        """Return NumPy's mean over the mapped data."""
        return self._memmap().mean(*args, **kwargs)

    def __array__(self, dtype: np.dtype | str | None = None, copy: bool | None = None) -> np.ndarray:
        array = np.asarray(self._memmap())
        if dtype is not None:
            return array.astype(dtype, copy=bool(copy))
        if copy:
            return array.copy()
        return array

    def __getitem__(self, key: Any) -> Any:
        return self._memmap()[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        self._detach_for_write()
        self._memmap()[key] = value

    def matlab_assign(self, key: Any, value: Any) -> None:
        """Assign using EEGLAB ``@mmo`` subscript rules.

        Numeric indices past the end grow that axis and fill the new samples
        with zeros. An empty value deletes the indexed entries. A key shorter
        than the array rank folds trailing dimensions together before that
        deletion, so two subscripts on a channels-by-samples-by-trials array
        address channels by samples-times-trials. A boolean mask is converted
        with ``find``: only ``True`` positions are removed, and an all-false
        mask leaves the mapping unchanged.

        With ``debug=True``, a write prints ``using same copy`` when it updates
        the current file, ``new copy created`` when copy-on-write replaces it,
        and ``new copy created, old deleted`` when growth or deletion replaces
        the file. Ordinary ``[]`` indexing does not grow, delete, or print.
        """
        if _is_empty_assignment(value):
            self._delete_at(key)
            return
        new_shape = _shape_after_growth(self._shape, key)
        grew = new_shape != self._shape
        copied = False
        if grew:
            self.resize(new_shape)
        else:
            copied = self._detach_for_write()
        if self.debug:
            if grew:
                print("new copy created, old deleted")
            elif copied:
                print("new copy created")
            else:
                print("using same copy")
        self._memmap()[key] = value

    def __len__(self) -> int:
        return len(self._memmap())

    def __iter__(self) -> Any:
        return iter(self._memmap())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._memmap(), name)

    def __copy__(self) -> "MemmapData":
        return MemmapData(
            self.path,
            self._shape,
            dtype=self._dtype,
            mode=self.mode,
            order=self.order,
            transposed=self.transposed,
            debug=self.debug,
            _backing=self._backing,
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> "MemmapData":
        copied = self.__copy__()
        memo[id(self)] = copied
        return copied

    def __repr__(self) -> str:
        return (
            f"MemmapData(path={str(self.path)!r}, shape={self._shape!r}, "
            f"dtype={self._dtype}, transposed={self.transposed})"
        )

    def __del__(self) -> None:
        if getattr(self, "_released", True):
            return
        self._released = True
        array = getattr(self, "_array", None)
        self._array = None
        if array is not None:
            array.flush()
        backing = getattr(self, "_backing", None)
        if backing is not None:
            backing.release()
        del array

    def _memmap(self) -> np.ndarray:
        if self._array is None:
            self._array = np.memmap(
                self.path,
                dtype=self._dtype,
                mode=self.mode,
                shape=_physical_shape(self._shape, self.transposed),
                order=self.order,
            )
            if self._backing.temporary:
                weakref.finalize(
                    self._array,
                    _finalize_temporary_map,
                    self._backing,
                    getattr(self._array, "_mmap", None),
                )
        if not self.transposed:
            return self._array
        if self.ndim == 2:
            return self._array.transpose(1, 0)
        return self._array.transpose(2, 0, 1)

    def _validate_backing_file(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"Memory-mapped data file not found: {self.path}")
        expected = self.size * self.dtype.itemsize
        actual = self.path.stat().st_size
        if actual == 0:
            raise ValueError(f"Memory-mapped data file is empty: {self.path}")
        if actual != expected:
            raise ValueError(f"Memory-mapped data file has {actual} bytes, expected {expected}")

    def _detach_for_write(self) -> bool:
        if self._backing.references <= 1 and self.mode != "r":
            return False
        self.flush()
        new_path, _owns_file = _output_mapping_path(None)
        shutil.copyfile(self.path, new_path)
        self._retarget(_BackingFile(new_path, temporary=True), mode="r+")
        return True

    def _delete_at(self, key: Any) -> None:
        indexers = _resolved_deletion_indexers(key, self.ndim)
        if _subscript_is_empty(indexers):
            return
        result = _deleted_array(np.asarray(self._memmap()), indexers)
        if result.size == 0:
            raise ValueError("MemmapData cannot represent an empty mapping")
        replacement = MemmapData.from_array(
            result,
            dtype=self.dtype,
            order=self.order,
            transposed=self.transposed and result.ndim in {2, 3},
        )
        self._adopt(replacement)
        if self.debug:
            print("new copy created, old deleted (length 1)")

    def _adopt(self, replacement: "MemmapData") -> None:
        replacement.flush()
        self._shape = replacement.shape
        self._dtype = replacement.dtype
        self.order = replacement.order
        self.transposed = replacement.transposed
        self._retarget(replacement._backing, mode="r+")

    def _retarget(self, backing: "_BackingFile", *, mode: str) -> None:
        array = self._array
        self._array = None
        if array is not None:
            array.flush()
        self._replace_backing(backing, mode=mode)
        del array

    def _replace_backing(self, backing: _BackingFile, *, mode: str) -> None:
        old_backing = self._backing
        backing.acquire()
        self._backing = backing
        self.mode = mode
        old_backing.release()


def _unlink_temporary(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except PermissionError:
        return


def _close_memmap(array: np.memmap) -> None:
    handle = getattr(array, "_mmap", None)
    if handle is None or getattr(handle, "closed", True):
        return
    handle.close()


def _finalize_temporary_map(backing: _BackingFile, handle: Any) -> None:
    if not backing.pending_delete:
        return
    if handle is not None and not getattr(handle, "closed", True):
        try:
            handle.close()
        except (BufferError, ValueError):
            return
    _unlink_temporary(backing.path)


def _is_empty_assignment(value: Any) -> bool:
    if value is None or isinstance(value, (str, bytes)):
        return False
    if isinstance(value, (int, float, complex, np.number)):
        return False
    try:
        return np.asarray(value).size == 0
    except (TypeError, ValueError):
        return False


def _is_colon(indexer: Any) -> bool:
    return isinstance(indexer, slice) and indexer.start is None and indexer.stop is None and indexer.step in (None, 1)


def _shape_after_growth(shape: tuple[int, ...], key: Any) -> tuple[int, ...]:
    indexers = _growth_indexers(key, len(shape))
    if indexers is None:
        return shape
    new_shape = list(shape)
    for axis, indexer in enumerate(indexers):
        extent = _indexer_extent(indexer, new_shape[axis])
        if extent > new_shape[axis]:
            new_shape[axis] = extent
    return tuple(new_shape)


def _growth_indexers(key: Any, ndim: int) -> tuple[Any, ...] | None:
    if key is Ellipsis:
        return (slice(None),) * ndim
    if not isinstance(key, tuple):
        key = (key,)
    if any(item is None for item in key):
        return None
    if sum(item is Ellipsis for item in key) > 1:
        return None
    if any(item is Ellipsis for item in key):
        index = key.index(Ellipsis)
        missing = ndim - (len(key) - 1)
        if missing < 0:
            return None
        key = key[:index] + (slice(None),) * missing + key[index + 1 :]
    if len(key) > ndim:
        if not all(_is_colon(item) for item in key[ndim:]):
            return None
        key = key[:ndim]
    if len(key) < ndim:
        key = key + (slice(None),) * (ndim - len(key))
    for item in key:
        if isinstance(item, np.ndarray) and item.dtype == bool:
            return None
    return key


def _indexer_extent(indexer: Any, length: int) -> int:
    if _is_colon(indexer):
        return length
    if isinstance(indexer, slice):
        if indexer.step is not None and indexer.step < 0:
            return length
        if indexer.stop is None or indexer.stop < 0:
            return length
        return max(length, int(indexer.stop))
    if isinstance(indexer, (int, np.integer)):
        index = int(indexer)
        if index < 0:
            return length
        return max(length, index + 1)
    array = np.asarray(indexer)
    if array.dtype == bool or array.size == 0 or not np.issubdtype(array.dtype, np.integer):
        return length
    if np.any(array < 0):
        return length
    return max(length, int(array.max()) + 1)


def _is_logical_mask(indexer: Any) -> bool:
    if isinstance(indexer, (bool, np.bool_)):
        return True
    if isinstance(indexer, np.ndarray):
        return indexer.dtype == bool
    return (
        isinstance(indexer, (list, tuple))
        and len(indexer) > 0
        and all(isinstance(item, (bool, np.bool_)) for item in indexer)
    )


def _matlab_find(indexer: Any) -> np.ndarray:
    """Return 0-based positions of ``True`` entries, in column-major order."""
    array = np.asarray(indexer, dtype=bool)
    return np.flatnonzero(np.reshape(array, -1, order="F"))


def _resolved_deletion_indexers(key: Any, ndim: int) -> list[Any]:
    # EEGLAB subsasgn converts logical subscripts with find before deletion.
    resolved = []
    for indexer in _deletion_indexers(key, ndim):
        if _is_logical_mask(indexer):
            resolved.append(_matlab_find(indexer))
        else:
            resolved.append(indexer)
    return resolved


def _subscript_is_empty(indexers: list[Any]) -> bool:
    """Return whether any subscript is an empty index list.

    MATLAB ``subsasgn`` returns the original object when a subscript is empty.
    A colon or numeric range is not empty. ``[]`` and an all-false mask are.
    """
    for indexer in indexers:
        if _is_colon(indexer) or isinstance(indexer, (slice, int, np.integer)):
            continue
        if np.asarray(indexer).size == 0:
            return True
    return False


def _deletion_indexers(key: Any, ndim: int) -> list[Any]:
    if not isinstance(key, tuple):
        key = (key,)
    indexers = list(key)
    while len(indexers) > ndim and _is_colon(indexers[-1]):
        indexers.pop()
    return indexers


def _deletion_positions(indexer: Any, length: int) -> np.ndarray:
    if isinstance(indexer, slice):
        return np.arange(length)[indexer]
    if _is_logical_mask(indexer):
        return _matlab_find(indexer)
    if isinstance(indexer, (int, np.integer)):
        index = int(indexer)
        if index < 0:
            index += length
        return np.asarray([index], dtype=int)
    positions = np.asarray(indexer, dtype=int).reshape(-1)
    return np.where(positions < 0, positions + length, positions)


def _deleted_array(array: np.ndarray, indexers: list[Any]) -> np.ndarray:
    """Delete MATLAB-style indices, folding trailing axes when the key is short."""
    non_colon = [axis for axis, indexer in enumerate(indexers) if not _is_colon(indexer)]
    if len(non_colon) > 1:
        raise ValueError("A null assignment can have only one non-colon index")
    if not non_colon:
        raise ValueError("MemmapData cannot represent an empty mapping")
    if len(indexers) == 1:
        flat = np.reshape(array, -1, order="F")
        remove = _checked_positions(_deletion_positions(indexers[0], flat.size), flat.size)
        keep = np.ones(flat.size, dtype=bool)
        keep[remove] = False
        result = flat[keep]
        column = array.shape[0] > 1 and all(size == 1 for size in array.shape[1:])
        if column:
            return result.reshape((-1, 1), order="F")
        return result.reshape((1, -1), order="F")

    dims = list(array.shape)
    if len(indexers) < len(dims):
        last = len(indexers) - 1
        dims = dims[:last] + [int(np.prod(dims[last:]))]
        array = np.reshape(array, dims, order="F")
    axis = non_colon[0]
    remove = _checked_positions(_deletion_positions(indexers[axis], dims[axis]), dims[axis])
    keep = np.ones(dims[axis], dtype=bool)
    keep[remove] = False
    selector = [slice(None)] * len(dims)
    selector[axis] = keep
    return np.asarray(array[tuple(selector)])


def _checked_positions(positions: np.ndarray, length: int) -> np.ndarray:
    if positions.size and (np.any(positions < 0) or np.any(positions >= length)):
        raise IndexError(f"index {int(positions[np.argmax((positions < 0) | (positions >= length))])} is out of bounds")
    return positions


def _physical_shape(shape: tuple[int, ...], transposed: bool) -> tuple[int, ...]:
    if not transposed:
        return shape
    if len(shape) == 2:
        return (shape[1], shape[0])
    if len(shape) == 3:
        return (shape[1], shape[2], shape[0])
    raise ValueError("Transposed storage requires a two- or three-dimensional shape")


def _output_mapping_path(filename: str | Path | None) -> tuple[Path, bool]:
    if filename is not None:
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path, False
    temporary = tempfile.NamedTemporaryFile(prefix="eegprep-mmo-", suffix=".fdt", delete=False)
    path = Path(temporary.name)
    temporary.close()
    return path, True


def mmo(
    data_file: str | Path | None,
    dimensions: tuple[int, ...],
    writable: bool = True,
    transposed: bool = False,
    debug: bool = False,
) -> MemmapData:
    """Construct an EEGLAB-compatible memory-mapped EEG data handle.

    ``dimensions`` are always logical channel-major dimensions. Passing
    ``data_file=None`` creates a temporary zero-filled sidecar.
    """
    shape = tuple(int(item) for item in dimensions)
    if data_file is None or str(data_file) == "":
        result = MemmapData.empty(shape, transposed=transposed)
        result.debug = bool(debug)
        return result
    return MemmapData(
        data_file,
        shape,
        mode="r+" if writable else "r",
        order="F",
        transposed=transposed,
        debug=debug,
    )


def mapped_output_like(source: Any, data: Any) -> Any:
    """Keep a derived EEG data array disk-backed when its source was mapped."""
    if not isinstance(source, MemmapData) or isinstance(data, MemmapData):
        return data
    return MemmapData.from_array(
        data,
        dtype=source.dtype,
        order=source.order,
        transposed=source.transposed,
    )


class OffloadedData:
    """Handle for a dataset intentionally evicted from memory under storedisk."""

    def __init__(
        self,
        set_path: str | Path,
        shape: tuple[int, ...],
        *,
        datfile_path: str | Path | None = None,
        dtype: np.dtype | str = FDT_DTYPE,
    ) -> None:
        self.set_path = Path(set_path)
        self.datfile_path = Path(datfile_path) if datfile_path else None
        self.shape = tuple(int(item) for item in shape)
        self.dtype = np.dtype(dtype)

    @property
    def ndim(self) -> int:
        """Return the number of EEG data dimensions."""
        return len(self.shape)

    @property
    def size(self) -> int:
        """Return the total sample count expected on disk."""
        return int(np.prod(self.shape))

    def __array__(self, dtype: np.dtype | str | None = None, copy: bool | None = None) -> np.ndarray:
        del dtype, copy
        raise RuntimeError(
            "EEG data is offloaded to disk; retrieve the dataset with eeg_retrieve() "
            "or EEGPrepSession.retrieve() before accessing samples."
        )

    def __getitem__(self, key: Any) -> Any:
        del key
        raise RuntimeError("EEG data is offloaded to disk; retrieve the dataset before accessing samples.")

    def __copy__(self) -> "OffloadedData":
        return OffloadedData(self.set_path, self.shape, datfile_path=self.datfile_path, dtype=self.dtype)

    def __deepcopy__(self, memo: dict[int, Any]) -> "OffloadedData":
        copied = self.__copy__()
        memo[id(self)] = copied
        return copied

    def __repr__(self) -> str:
        return f"OffloadedData(set_path={str(self.set_path)!r}, shape={self.shape!r})"


def storedisk_enabled() -> bool:
    """Return whether EEGLAB-style one-resident-dataset storage is enabled."""
    return bool(int(EEG_OPTIONS.get("option_storedisk", 0) or 0))


def _metadata_int(eeg: dict[str, Any], key: str, default: int) -> int:
    """Return one EEG count, keeping an explicit 0."""
    value = eeg.get(key, default)
    if value is None or value == "":
        return default
    return int(value)


def eeg_data_shape(eeg: dict[str, Any]) -> tuple[int, ...]:
    """Return the channel-major EEG data shape from metadata."""
    nbchan = _metadata_int(eeg, "nbchan", 0)
    pnts = _metadata_int(eeg, "pnts", 0)
    trials = _metadata_int(eeg, "trials", 1)
    if trials == 1:
        return (nbchan, pnts)
    return (nbchan, pnts, trials)


def is_dat_file(filename: str | Path) -> bool:
    """Match the final three characters as in eeg_getdatact.m."""
    return str(filename).lower().endswith("dat")


def reshape_samples(values: np.ndarray, filename: str | Path, shape: tuple[int, ...]) -> np.ndarray:
    """Restore channels, time and trials from a flat .fdt or legacy .dat file."""
    if is_dat_file(filename):
        frames = int(np.prod(shape[1:]))
        values = np.asfortranarray(values.reshape(frames, shape[0], order="F").T)
    return values.reshape(shape, order="F")


def write_fdt(data: Any, filename: str | Path, eeg: dict[str, Any], *, transposed: bool = False) -> None:
    """Write EEG data as float32 in .fdt order or transposed legacy .dat order."""
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    same_backing_file = _same_backing_file(data, path)
    array = np.asarray(data, dtype=FDT_DTYPE)
    if same_backing_file:
        array = array.copy()
        _close_backing_memmap(data)
    shape = eeg_data_shape(eeg)
    if array.shape != shape:
        if array.size != int(np.prod(shape)):
            raise ValueError(f"EEG data shape {array.shape} does not match metadata shape {shape}")
        array = array.reshape(shape, order="F")
    nbchan = _metadata_int(eeg, "nbchan", 0)
    frames = _metadata_int(eeg, "pnts", 0) * _metadata_int(eeg, "trials", 1)
    matrix = array.reshape((nbchan, frames), order="F")
    if transposed:
        matrix = matrix.T
    np.asfortranarray(matrix).ravel(order="F").tofile(path)


def _same_backing_file(data: Any, path: Path) -> bool:
    """Return whether ``data`` maps the sidecar currently being rewritten."""
    try:
        target = path.resolve()
    except OSError:
        target = path.absolute()
    if isinstance(data, MemmapData):
        try:
            return data.path.resolve() == target
        except OSError:
            return data.path.absolute() == target
    if isinstance(data, np.memmap) and getattr(data, "filename", None):
        try:
            return Path(data.filename).resolve() == target
        except OSError:
            return Path(data.filename).absolute() == target
    return False


def _close_backing_memmap(data: Any) -> None:
    if isinstance(data, MemmapData):
        data.close()
        return
    if isinstance(data, np.memmap):
        data.flush()
        mmap_handle = getattr(data, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()


def read_fdt(filename: str | Path, eeg: dict[str, Any]) -> np.ndarray:
    """Read an EEGLAB .fdt or legacy .dat sidecar into memory."""
    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(f"EEG data sidecar not found: {path}")
    shape = eeg_data_shape(eeg)
    values = np.fromfile(path, dtype=FDT_DTYPE)
    expected = int(np.prod(shape))
    if values.size != expected:
        raise ValueError(f"EEG data sidecar has {values.size} samples, expected {expected}")
    if not EEG_OPTIONS["option_single"]:
        # eeg_getdatact.m:243 reads 'float32' into double without option_single.
        values = values.astype(np.float64)
    return reshape_samples(values, path, shape)


def memmap_fdt(filename: str | Path, eeg: dict[str, Any], *, mode: str = "r+") -> MemmapData:
    """Return a NumPy-compatible memory map for an EEGLAB .fdt or legacy .dat sidecar."""
    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(f"EEG data sidecar not found: {path}")
    # Match EEGLAB's ordinary .dat read even when mapped (sccn/eeglab#1453).
    return MemmapData(path, eeg_data_shape(eeg), dtype=FDT_DTYPE, mode=mode, order="F", transposed=is_dat_file(path))


def dataset_set_path(eeg: dict[str, Any]) -> Path | None:
    """Return the dataset ``.set`` path from EEG metadata when available."""
    filename = _metadata_string(eeg.get("filename"))
    if not filename:
        return None
    path = Path(filename)
    if path.is_absolute():
        return path
    filepath = _metadata_string(eeg.get("filepath"))
    return Path(filepath) / path.name if filepath else path


def dataset_datfile_path(eeg: dict[str, Any]) -> Path | None:
    """Return the resolved sidecar path when EEG metadata names one."""
    data = eeg.get("data")
    if isinstance(data, MemmapData):
        return data.path
    datfile = _metadata_string(eeg.get("datfile"))
    if not datfile and isinstance(data, str) and data not in {"", "in set file"}:
        datfile = data
    if not datfile:
        return None
    path = Path(datfile)
    if path.is_absolute():
        return path
    filepath = _metadata_string(eeg.get("filepath"))
    return Path(filepath) / path.name if filepath else path


def _metadata_string(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        if value.size == 1:
            return str(value.reshape(-1)[0])
    return str(value)


def has_resident_data(eeg: dict[str, Any]) -> bool:
    """Return true when ``EEG.data`` currently occupies process memory or a map."""
    data = eeg.get("data")
    if data is None or isinstance(data, OffloadedData):
        return False
    if isinstance(data, str):
        return False
    if isinstance(data, np.ndarray):
        return data.size > 0
    if isinstance(data, list):
        return len(data) > 0
    return True


def offload_storedisk_datasets(alleeg: list[dict[str, Any]], current_indices: set[int]) -> None:
    """Replace non-current saved dataset arrays with offloaded disk handles."""
    if not storedisk_enabled():
        return
    for index, dataset in enumerate(alleeg, start=1):
        if index in current_indices or not isinstance(dataset, dict) or not dataset:
            continue
        if not has_resident_data(dataset):
            continue
        saved_state = str(dataset.get("saved") or "").lower()
        if saved_state == "justloaded":
            dataset["saved"] = "yes"
            saved_state = "yes"
        if saved_state != "yes":
            raise RuntimeError(f"Cannot offload unsaved dataset {index}; save it first.")
        set_path = dataset_set_path(dataset)
        if set_path is None or not set_path.exists():
            raise RuntimeError(f"Cannot offload dataset {index}; save it to a .set file first.")
        datfile_path = dataset_datfile_path(dataset)
        dataset["data"] = OffloadedData(
            set_path,
            eeg_data_shape(dataset),
            datfile_path=datfile_path if datfile_path and datfile_path.exists() else None,
        )


def dataset_with_loaded_data(eeg: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a dataset with offloaded sample data loaded from its ``.set`` file."""
    data = eeg.get("data")
    loaded = deepcopy(eeg)
    if not isinstance(data, OffloadedData):
        return loaded
    from eegprep.functions.popfunc.pop_loadset import pop_loadset

    # EEGLAB eeg_retrieve.m: eeg_checkset(EEG, 'loaddata') loads only EEG.data, keeping in-memory fields.
    loaded["data"] = pop_loadset(str(data.set_path), verbose="off")["data"]
    return loaded
