# compat-v0.2.0

A store written by the v0.2.0 line, kept so current code is tested against data
an older build wrote. `crates/daemon/tests/compat_store.rs` copies this
directory to a temp dir, opens it, and rebuilds a fresh store from the log.

- `liam.db`: the database after a TRUNCATE checkpoint, with no `-wal` file.
- `liam.log/`: the encrypted event log with its key registry.
- `master.key`: the key for that log. It is a **published test value**, the
  bytes 0x00 to 0x1f. It protects no data and is the same on every
  regeneration. Never use it for a real store.

Do not edit these files by hand. To regenerate, run the command in `SOURCE`,
review the output in `target/compat-regen/`, and copy it here.
