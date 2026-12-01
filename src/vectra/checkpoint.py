"""Bounded pickle-free checkpoints written atomically as manifest JSON plus NPZ."""
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
from tempfile import NamedTemporaryFile, TemporaryFile
import zipfile

import numpy as np

from .config import VectraConfig, strict_json
from .network.topology import GroupStatistics
from .numerics import finite

_SCHEMA = 1
_MAX_MANIFEST = 4 << 20
_MAX_FILE = 1 << 30
_MAX_RECORDS = 60_000
_MAX_CENTRAL = 8 << 20
_CHUNK = 1 << 20
_HEADER = 4096
_ROOT = frozenset(("schema", "config", "config_sha256", "status", "tokenizer", "state_batch",
                   "version", "topology", "codebook_version", "arrays", "npz_sha256"))


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _bytes(array):
    return memoryview(array.reshape(-1).view(np.uint8))


def _counter(number, name):
    if type(number) is not int or not 0 <= number <= 2**63-1:
        raise ValueError(f"Invalid {name}")
    return number


def _guard_zip(stream, maximum_members):
    """Limit the directory before zipfile allocates per-member metadata."""
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    if not 22 <= size <= _MAX_FILE:
        raise ValueError("Archive exceeds size limits")
    stream.seek(-22, os.SEEK_END)
    sign, disk, dir_disk, on_disk, count, central, offset, comment = struct.unpack(
        "<4s4H2IH", stream.read(22))
    if (sign != b"PK\x05\x06" or disk or dir_disk or on_disk != count or comment
            or count > maximum_members or central > _MAX_CENTRAL or offset+central+22 != size):
        raise ValueError("Unsupported or oversized ZIP directory")
    stream.seek(offset)
    central_end = offset + central
    for _ in range(count):
        fixed = stream.read(46)
        if len(fixed) != 46 or fixed[:4] != b"PK\x01\x02":
            raise ValueError("Invalid ZIP central record")
        lengths = struct.unpack_from("<3H", fixed, 28)
        position = stream.tell()+sum(lengths)
        if position > central_end:
            raise ValueError("ZIP central record exceeds its directory")
        stream.seek(position)
    if stream.tell() != central_end:
        raise ValueError("ZIP record count does not match its directory")
    stream.seek(0)


def _members(zipped, maximum):
    """Check unique flat names and cumulative declared uncompressed bytes."""
    entries = zipped.infolist()
    names = {}
    total = 0
    for entry in entries:
        if (entry.filename in names or entry.filename != entry.orig_filename
                or entry.is_dir() or "/" in entry.filename or "\\" in entry.filename
                or entry.flag_bits & 1 or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
            raise ValueError("Unexpected ZIP member")
        total += entry.file_size
        if total > maximum:
            raise ValueError("Archive uncompressed size exceeds limit")
        names[entry.filename] = entry
    return names


def _describe(array):
    return {"shape": list(array.shape), "dtype": array.dtype.str,
            "bytes": array.nbytes, "sha256": _sha(_bytes(array))}


def _hash_copy(source, destination=None, maximum=_MAX_FILE):
    digest = hashlib.sha256()
    count = 0
    while block := source.read(_CHUNK):
        count += len(block)
        if count > maximum:
            raise ValueError("Checkpoint member exceeds size limit")
        digest.update(block)
        if destination is not None:
            destination.write(block)
    return digest.hexdigest()


def _metadata(model, state):
    topo = model._topology
    config = model.config.to_dict()
    return {
        "schema": _SCHEMA, "config": config, "config_sha256": _sha(_json(config)),
        "status": model.checkpoint_status, "tokenizer": model.tokenizer_metadata(),
        "state_batch": None if state is None else state.batch_size, "version": model.version,
        "codebook_version": model.codebook.version,
        "topology": {"version": topo.version, "epoch": topo.epoch, "neighbors": topo.neighbors,
                     "statistics": [[layer, group, asdict(stats)]
                                    for (layer, group), stats in sorted(topo.statistics.items())],
                     "events": topo.events},
    }


def save_checkpoint(model, path, include_state=False, *, state=None):
    """Persist one atomic container. The runtime state is opt-in and caller-owned."""
    if type(include_state) is not bool or include_state != (state is not None):
        raise ValueError("Supply state exactly when include_state=True")
    path = Path(path)
    c, b = model.config, model.backend
    raw_path = outer_path = None
    with model._lock, model.codebook._lock:
        try:
            if state is not None:
                model._check_state(state, state.batch_size)
            arrays = {name: (array, b) for name, (_, array) in model._named_arrays().items()}
            arrays.update({f"codebook.{name}": (array, None)
                           for name, array in model.codebook._arrays().items()})
            if state is not None:
                arrays.update({f"state.{name}": (array, b) for name, array in state.arrays().items()})
            if len(arrays) > _MAX_RECORDS:
                raise ValueError("Checkpoint has too many arrays")
            projected = sum(array.nbytes + 256 for array, _ in arrays.values())
            if projected+_MAX_MANIFEST > _MAX_FILE:
                raise ValueError("Checkpoint exceeds size limit")
            # Apply the reader's allocation limit before creating or replacing a file.
            budget_batch = c.batch_size if state is None else max(c.batch_size, state.batch_size)
            c.preflight(budget_batch, device=b.device,
                        extra_bytes=2*sum(array.nbytes for array, _ in arrays.values()))
            manifest = _metadata(model, state)
            manifest["arrays"] = {}
            with NamedTemporaryFile(dir=path.parent, prefix=".vectra-", delete=False) as stream:
                raw_path = Path(stream.name)
                with zipfile.ZipFile(stream, "w", allowZip64=False) as archive:
                    for name, (array, backend) in arrays.items():
                        value = array if backend is None else backend.to_numpy(array)
                        value = np.ascontiguousarray(value)
                        finite(name, value)
                        manifest["arrays"][name] = _describe(value)
                        with archive.open(name+".npy", "w") as item:
                            np.lib.format.write_array(item, value, allow_pickle=False)
                stream.flush()
            with raw_path.open("rb") as stream:
                manifest["npz_sha256"] = _hash_copy(stream)
            payload = _json(manifest)
            if len(payload) > _MAX_MANIFEST or raw_path.stat().st_size+len(payload)+4096 > _MAX_FILE:
                raise ValueError("Checkpoint manifest or archive exceeds size limit")
            with NamedTemporaryFile(dir=path.parent, prefix=".vectra-", delete=False) as stream:
                outer_path = Path(stream.name)
                with zipfile.ZipFile(stream, "w", allowZip64=False) as archive:
                    archive.writestr("manifest.json", payload)
                    with raw_path.open("rb") as source, archive.open("arrays.npz", "w") as item:
                        shutil.copyfileobj(source, item, _CHUNK)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(outer_path, path)
        finally:
            for temporary in (raw_path, outer_path):
                if temporary is not None:
                    temporary.unlink(missing_ok=True)


def _topology(config, item):
    expected = {"version", "epoch", "neighbors", "statistics", "events"}
    if not isinstance(item, dict) or item.keys() != expected:
        raise ValueError("Invalid topology manifest")
    version = _counter(item["version"], "topology version")
    epoch = _counter(item["epoch"], "topology epoch")
    if version > epoch or (config.frozen_topology and (version or epoch or item["statistics"] or item["events"])):
        raise ValueError("Invalid frozen topology or epoch")
    groups, layers = config.groups, config.layers
    shape = item["neighbors"]
    if not isinstance(shape, list) or len(shape) != layers:
        raise ValueError("Invalid topology layers")
    neighbors = []
    for row in shape:
        if not isinstance(row, list) or len(row) != groups:
            raise ValueError("Invalid topology groups")
        entries = []
        for j, edges in enumerate(row):
            if (not isinstance(edges, list) or not 1 <= len(edges) <= min(4, groups)
                    or any(type(source) is not int or not 0 <= source < groups for source in edges)
                    or edges != sorted(set(edges)) or j not in edges
                    or (config.frozen_topology and edges != sorted({j, (j-1) % groups}))):
                raise ValueError("Invalid checkpoint neighbors")
            entries.append(tuple(edges))
        neighbors.append(tuple(entries))
    raw_statistics = item["statistics"]
    if not isinstance(raw_statistics, list) or len(raw_statistics) > groups*layers:
        raise ValueError("Invalid topology statistics list")
    statistics = {}
    for entry in raw_statistics:
        if not isinstance(entry, list) or len(entry) != 3:
            raise ValueError("Invalid topology statistic")
        layer, group, values = entry
        if (type(layer) is not int or type(group) is not int or not 0 <= layer < layers
                or not 0 <= group < groups or (layer, group) in statistics
                or not isinstance(values, dict) or values.keys() != GroupStatistics.__dataclass_fields__.keys()):
            raise ValueError("Invalid topology statistic address or fields")
        for key in ("edges", "candidates"):
            if (not isinstance(values[key], list) or len(values[key]) > groups or
                    any(not isinstance(pair, list) or len(pair) != 2 for pair in values[key])):
                raise ValueError("Invalid topology score list")
            values[key] = tuple(tuple(pair) for pair in values[key])
        statistics[(layer, group)] = GroupStatistics(**values)
    events = item["events"]
    if not isinstance(events, list) or len(events) != min(256, version):
        raise ValueError("Invalid topology event log length")
    start = version-len(events)+1
    for index, event in enumerate(events, start):
        if not isinstance(event, list) or len(event) != 5:
            raise ValueError("Invalid topology event")
        step, layer, group, removed, added = event
        if (type(step) is not int or step != index or type(layer) is not int or not 0 <= layer < layers
                or type(group) is not int or not 0 <= group < groups or removed == added
                or any(value is not None and (type(value) is not int or value == group
                                             or not 0 <= value < groups) for value in (removed, added))):
            raise ValueError("Invalid topology event details")
    return tuple(neighbors), statistics, tuple(tuple(event) for event in events), version, epoch


def _schema(config, neighbors, batch):
    c = config
    dtype = np.dtype(c.dtype)
    arrays = {"embedding": ((c.vocab_size, c.width), dtype),
              "head.weight": ((c.width, c.vocab_size), dtype), "head.bias": ((c.vocab_size,), dtype)}
    for layer, groups in enumerate(neighbors):
        for j, edges in enumerate(groups):
            p = f"group.{layer}.{j}."
            arrays[p+"weight"] = ((c.d, (len(edges)+1)*c.d), dtype)
            arrays[p+"bias"] = ((c.d,), dtype)
            arrays[p+"decoder"] = ((c.d, c.code_size), dtype)
            arrays[p+"decoder_bias"] = ((c.code_size,), dtype)
    arrays["codebook.binary"] = ((c.vocab_size, max(1, (c.vocab_size-1).bit_length())), dtype)
    if c.context_code_size:
        arrays["codebook.projection"] = ((c.width, c.context_code_size), dtype)
    if c.code_mode in ("binary_context_ema", "adaptive_semantic"):
        arrays["codebook.projection"] = ((c.width, c.semantic_size), dtype)
        arrays["codebook.semantic"] = ((c.vocab_size, c.semantic_size), dtype)
        arrays["codebook.counts"] = ((c.vocab_size,), np.dtype("int64"))
    if batch is not None:
        arrays["state.hidden"] = ((batch, c.layers, c.width), dtype)
        if c.usage_balance:
            arrays["state.routing_usage"] = ((batch, c.layers, c.groups), dtype)
        m = c.memory
        if m.enabled:
            arrays["state.memory"] = ((batch, m.value_size, m.key_size), dtype)
        if m.protection:
            arrays["state.protection"] = ((batch, m.key_size, m.slots), dtype)
            arrays["state.protection_usage"] = ((batch, m.slots), dtype)
    return arrays


def _digest(value):
    if type(value) is not str or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError("Invalid digest field")


def _verify_descriptions(expected, descriptions):
    if not isinstance(descriptions, dict) or expected.keys() != descriptions.keys():
        raise ValueError("Unexpected checkpoint array names")
    data_bytes = 0
    for name, (shape, dtype) in expected.items():
        item = descriptions[name]
        size = math.prod(shape)*dtype.itemsize
        if (not isinstance(item, dict) or item.keys() != {"shape","dtype","bytes","sha256"}
                or not isinstance(item["shape"], list) or any(type(value) is not int for value in item["shape"])
                or tuple(item["shape"]) != shape or item["dtype"] != dtype.str or type(item["bytes"]) is not int
                or item["bytes"] != size):
            raise ValueError(f"Invalid array specification: {name}")
        _digest(item["sha256"])
        data_bytes += size
    return data_bytes


def _read_array(archive, item, shape, dtype, metadata):
    if not metadata["bytes"] < item.file_size <= metadata["bytes"]+_HEADER+32:
        raise ValueError("Invalid NPY member size")
    with archive.open(item) as stream:
        version = np.lib.format.read_magic(stream)
        readers = {(1, 0): np.lib.format.read_array_header_1_0,
                   (2, 0): np.lib.format.read_array_header_2_0}
        if version not in readers:
            raise ValueError("Unsupported NPY version")
        # Validate the length before the NPY header reader can allocate it.
        length_size = 2 if version == (1, 0) else 4
        header_bytes = int.from_bytes(stream.read(length_size), "little")
        if not 0 < header_bytes <= _HEADER:
            raise ValueError("Oversized NPY header")
        stream.seek(8)
        actual, fortran, disk_dtype = readers[version](stream, max_header_size=_HEADER)
        if (actual != shape or fortran or disk_dtype != dtype or disk_dtype.hasobject
                or item.file_size-stream.tell() != metadata["bytes"]):
            raise ValueError("Invalid NPY header or payload size")
        value = np.empty(shape, dtype)
        view = _bytes(value)
        for offset in range(0, len(view), _CHUNK):
            target = view[offset:offset+_CHUNK]
            if stream.readinto(target) != len(target):
                raise ValueError("Truncated NPY member")
        if stream.read(1) or _sha(view) != metadata["sha256"]:
            raise ValueError("Array checksum mismatch")
        finite(item.filename, value)
        return value


def _load_data(path, strict, device):
    with open(path, "rb") as handle:
        _guard_zip(handle, 2)
        with zipfile.ZipFile(handle) as bundle:
            outer = _members(bundle, _MAX_FILE)
            if outer.keys() != {"manifest.json","arrays.npz"} or outer["manifest.json"].file_size > _MAX_MANIFEST:
                raise ValueError("Unexpected checkpoint container")
            manifest = strict_json(bundle.read("manifest.json").decode("utf-8"))
            if (not isinstance(manifest, dict) or not _ROOT <= manifest.keys()
                    or (strict and manifest.keys() != _ROOT) or type(manifest["schema"]) is not int
                    or manifest["schema"] != _SCHEMA):
                raise ValueError("Unsupported checkpoint manifest")
            config = VectraConfig.from_dict(manifest["config"])
            if _sha(_json(config.to_dict())) != manifest["config_sha256"]:
                raise ValueError("Configuration checksum mismatch")
            if manifest["status"] not in ("initialized_untrained", "unknown_external"):
                raise ValueError("Invalid checkpoint provenance")
            _counter(manifest["version"], "model version")
            _counter(manifest["codebook_version"], "codebook version")
            _digest(manifest["npz_sha256"])
            batch = manifest["state_batch"]
            if batch is not None:
                _counter(batch, "state batch size")
            budget_batch = config.batch_size if batch is None else max(batch, config.batch_size)
            config.preflight(budget_batch, device=device)
            count = 4*config.layers*config.groups + 4  # weights, head, embedding, binary code
            if config.code_mode in ("binary_context_ema", "adaptive_semantic"):
                count += 3
            elif config.context_code_size:
                count += 1
            if batch is not None:
                count += 1 + config.usage_balance + config.memory.enabled + 2*config.memory.protection
            if count > _MAX_RECORDS:
                raise ValueError("Configuration has too many checkpoint arrays")
            topo = _topology(config, manifest["topology"])
            if topo[3] > manifest["version"]:
                raise ValueError("Topology revision exceeds model revision")
            expected = _schema(config, topo[0], batch)
            size = _verify_descriptions(expected, manifest["arrays"])
            config.preflight(budget_batch, device=device, extra_bytes=2*size)
            max_npz = min(_MAX_FILE, size+len(expected)*(_HEADER+512)+22)
            if outer["arrays.npz"].file_size > max_npz:
                raise ValueError("NPZ exceeds configured array size budget")
            with TemporaryFile() as scratch, bundle.open("arrays.npz") as source:
                if _hash_copy(source, scratch, max_npz) != manifest["npz_sha256"]:
                    raise ValueError("NPZ checksum mismatch")
                _guard_zip(scratch, len(expected))
                with zipfile.ZipFile(scratch) as archive:
                    members = _members(archive, size+len(expected)*(_HEADER+32))
                    if members.keys() != {name+".npy" for name in expected}:
                        raise ValueError("Unexpected NPZ members")
                    arrays = {name: _read_array(archive, members[name+".npy"], shape, dtype,
                                                manifest["arrays"][name])
                              for name, (shape, dtype) in expected.items()}
    return config, topo, manifest, arrays


def load_checkpoint(path, strict=True, *, backend="numpy", device="cpu", return_state=False):
    """Load an untrusted numeric container with version, shape, checksum and size checks."""
    from .model import VectraModel
    if type(strict) is not bool or type(return_state) is not bool:
        raise ValueError("Checkpoint options must be boolean")
    try:
        config, topo, manifest, arrays = _load_data(path, strict, device)
    except (zipfile.BadZipFile, struct.error, EOFError, UnicodeError, TypeError, KeyError, OverflowError) as error:
        raise ValueError("Malformed VECTRA checkpoint") from error
    model = VectraModel.initialize(config, backend=backend, device=device)
    if model.tokenizer_metadata() != manifest["tokenizer"]:
        raise ValueError("Incompatible tokenizer metadata")
    model._topology._validate_statistics(topo[1], topo[0])
    (model._topology.neighbors, model._topology.statistics, model._topology.events,
     model._topology.version, model._topology.epoch) = topo
    b = model.backend
    with b.guard():
        parameters = {name: b.array(arrays[name]) for name in model._named_arrays()}
        model._embedding, model._groups, model._head, model._head_bias = model._assemble_parameters(parameters)
        fixed = model.codebook._arrays()
        for name in ("binary", "projection"):
            if name in fixed and not np.array_equal(fixed[name], arrays[f"codebook.{name}"]):
                raise ValueError(f"Fixed codebook asset does not match seed: {name}")
        if "semantic" in fixed:
            semantic, counts = arrays["codebook.semantic"], arrays["codebook.counts"]
            if (np.any(np.abs(semantic) > 1) or np.any(counts < 0)
                    or np.any((counts == 0) & (semantic != 0).any(axis=1))):
                raise ValueError("Invalid semantic EMA state")
            model.codebook._semantic, model.codebook._counts = semantic, counts
        model.codebook.version = manifest["codebook_version"]
        model._version = manifest["version"]
        # The archive's provenance field is self-declared.
        model._checkpoint_status = "unknown_external"
        batch = manifest["state_batch"]
        state = None
        if batch is not None:
            tensors = {name[6:]: b.array(value) for name, value in arrays.items() if name.startswith("state.")}
            from .state import ModelState
            state = ModelState(b, *(tensors.get(name) for name in (
                "hidden","routing_usage","memory","protection","protection_usage")),
                config.active_groups/config.groups)
            model._check_state(state, batch)
    return (model, state) if return_state else model
