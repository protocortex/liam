# Backing up the key

[Back to the docs index](../README.md)

LIAM encrypts its event log. Every row is sealed under a data key, and one
master key wraps the data keys. The master key is not kept beside the log, so a
copy of the log directory alone opens nothing.

That is also the risk. **If you lose the master key, you lose the data in the
log.** There is no escrow and no way to rebuild the key. The database can be
rebuilt from the log, so the log is the record, and the log cannot be read
without the key. Keep a recovery copy of the key before you rely on a store.

## Export the key

```
liam key export ~/safe/liam-recovery.key
```

The command writes the master key to a new file that only you can read (mode
0600). It refuses to replace a file that exists, and it never makes a key: if
there is no key yet, start `liamd` once first. The copy is the raw key, the same
format as a key file, so it needs no conversion to use.

If the export is interrupted, a hidden file named `.<name>.<hex>.tmp` can stay
beside the target. It holds the key, so delete it.

Keep the copy apart from the store: a password manager, an encrypted volume or
another machine. A copy next to the log gives no protection, and a backup of
the log without the key restores nothing.

## Where the key lives

- macOS: the login keychain, item `liam` / `log-master-key`. `liam setup`
  makes it through `/usr/bin/security`. If the keychain is locked, `liamd`
  stops and tells you why. It does not retry.
- Elsewhere, or when `liam setup` falls back to a file: `~/.liam/liam.key`, or
  the file `encryption.key_file` names, with mode 0600.

`liam key move --to file` or `--to keychain` moves the key between the two.

The key is made once and never replaced. If a log already has a key registry
and the key is missing, `liamd` stops and does not make a new key, because a
new key could not open the old data.

## Restore from the copy

Point LIAM at the copy as a key file in `liam.toml`:

```toml
[encryption]
master_key = "file"
key_file = "~/safe/liam-recovery.key"
```

The file must be mode 0600 and 32 bytes long. Start `liamd` and the log opens.