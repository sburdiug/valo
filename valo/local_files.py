"""Validate data-supplied filenames before any file or network lookup."""

from io import BytesIO
import os
from pathlib import Path, PureWindowsPath
import re
import stat


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
        raise ValueError(f"Invalid identifier: {value!r}")
    return value


def safe_child(base, relative):
    """Only plain files and directories below a caller-selected root, on either OS."""
    if not isinstance(relative, (str, Path)):
        raise ValueError("Expected a relative path")
    name = PureWindowsPath(relative)
    if name.anchor or not name.parts or any(
        part == ".." or part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
        or re.search(r'[\x00-\x1f<>:"|?*]', part) for part in name.parts
    ):
        raise ValueError(f"Invalid relative path: {relative!r}")
    # Check components in order. Resolving a junction first could already contact a share.
    child = Path(base)
    for part in name.parts:
        child /= part
        try:
            info = child.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Links are not allowed in data paths: {child}")
    return child


def reviewed_frame(labels, frame, frames_root=None):
    """Local raw frames or the same run in the established data/labels + data/analysis layout."""
    folder = labels.parent.resolve()
    value = frame.replace("\\", "/")
    prefix = f"../../analysis/{folder.name}/frames/"
    if frames_root is not None:
        prefix = Path(os.path.relpath(frames_root, folder)).as_posix() + "/"
        if value.startswith(prefix):
            return safe_child(frames_root.resolve(), value[len(prefix):])
    elif folder.parent == Path("data/labels").resolve() and value.startswith(prefix):
        return safe_child(Path("data/analysis").resolve(), f"{folder.name}/frames/" + value[len(prefix):])
    return safe_child(folder, value)


def run_file(path, directory):
    """Legacy exports store absolute paths to evidence in local output and temp runs."""
    path = Path(path)
    if not path.anchor:
        return safe_child(directory, path)
    directory = directory.resolve()
    if not path.is_relative_to(directory):
        raise ValueError(f"Evidence outside the selected run: {path}")
    return safe_child(directory, path.relative_to(directory))


def png_bytes(path):
    from PIL import Image

    limit = 32 * 1024**2
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit or not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Invalid PNG reference: {path}")
    with Image.open(BytesIO(raw), formats=["PNG"]) as image:
        image.verify()
    return raw
