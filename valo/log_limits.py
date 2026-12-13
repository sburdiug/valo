"""Limits apply to decoded bytes, including newlines, for both live and saved logs."""

MAX_LINE_BYTES = 4 * 1024**2
MAX_LOG_BYTES = 8 * 1024**3


def check_size(line, total):
    if line > MAX_LINE_BYTES:
        raise ValueError("Event log line too large")
    if total > MAX_LOG_BYTES:
        raise ValueError("Event log exceeds the uncompressed size limit")


def checked_lines(stream):
    total = 0
    while line := stream.readline(min(MAX_LINE_BYTES, MAX_LOG_BYTES - total) + 1):
        total += len(line)
        check_size(len(line), total)
        yield line.decode("utf-8")
