# Telemetry thread

`thread.py` reads the SCS telemetry block 50 times a second and publishes `TelemetryData`.

## Reading the block (`block.py`)

`truck_telemetry` decodes the whole 32 KB block into a dict on every read: 0.62 ms, nearly 4 % of a
core, for some 40 fields MonoCruise uses. `BlockReader` maps the same block and decodes only those, with
one `struct` per table: 7 us (2027-01-01).

- The offsets in `block.py` are plugin revision 12's. Any other revision goes to the library.
- The first block is decoded both ways and compared. One field that differs hands every later read to
  the library, for good, with a log line.
- Text (truck id, wheel substances) is decoded again only when its bytes change.
- The trailer list stops at the first slot without an attached trailer. Arrays are tuples.
- An inactive SDK closes the mapping, so a game that restarts gets a fresh one.

To add a field: put its offset and type in `_FIELDS` (or `_TRAILER_FIELDS`), as the library's
`telemetry_version.py` lays them out. `tests/test_telemetry_block.py` compares both wherever the library
is installed. `lv_accelerationX` is the exception: only `thread.py` may name it, so the thread hands it in.

## Without a game

After 3 s without one the thread looks four times a second. It is back at full rate with the first
answer. The last game played is saved only when it changes.
