// SPDX-License-Identifier: Apache-2.0

//! A Keychain backend that drives `/usr/bin/security`, so items are made and
//! read by a binary the Keychain already trusts and no access prompt appears.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use zeroize::Zeroizing;

use super::{CryptoError, KeychainItems, KEY_LEN};

/// The system `security` tool, which the Keychain already trusts.
pub const SECURITY_TOOL: &str = "/usr/bin/security";
/// Long enough for a normal call, short enough to surface a waiting prompt.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(10);

/// Exit status of `security find-generic-password` for a missing item
/// (errSecItemNotFound).
const ITEM_NOT_FOUND_STATUS: i32 = 44;
const POLL_INTERVAL: Duration = Duration::from_millis(10);

/// What a finished child printed. Stdout may carry a secret, so it is zeroized.
struct Output {
    status: ExitStatus,
    stdout: Zeroizing<Vec<u8>>,
    stderr: String,
}

/// Runs the `security` tool at `program`, killing any call that outlasts `timeout`.
pub struct SecurityToolKeychain {
    pub program: PathBuf,
    pub timeout: Duration,
}

impl SecurityToolKeychain {
    pub fn new(program: PathBuf, timeout: Duration) -> Self {
        Self { program, timeout }
    }

    /// Runs the tool with `args`, feeds it `stdin`, and waits up to `self.timeout`.
    fn run(&self, args: &[&str], stdin: Option<&[u8]>) -> Result<Output, CryptoError> {
        let mut child = Command::new(&self.program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                CryptoError::Keychain(format!("could not start the security tool: {e}"))
            })?;

        let stdout = drain(child.stdout.take());
        let stderr = drain(child.stderr.take());
        if let Some(mut pipe) = child.stdin.take() {
            if let Some(input) = stdin {
                if let Err(e) = pipe.write_all(input) {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(CryptoError::Keychain(format!(
                        "could not write to the security tool: {e}"
                    )));
                }
            }
        }

        let deadline = Instant::now() + self.timeout;
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) if Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(CryptoError::Keychain(format!(
                        "the security tool did not finish within {:?}: a Keychain prompt may be \
                         waiting for approval, or the Keychain is locked",
                        self.timeout
                    )));
                }
                Ok(None) => thread::sleep(POLL_INTERVAL),
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(CryptoError::Keychain(format!(
                        "could not wait for the security tool: {e}"
                    )));
                }
            }
        };

        Ok(Output {
            status,
            stdout: Zeroizing::new(collect(stdout)),
            stderr: String::from_utf8_lossy(&collect(stderr)).trim().to_owned(),
        })
    }

    fn fail(what: &str, out: &Output) -> CryptoError {
        CryptoError::Keychain(format!("{what} failed with {}: {}", out.status, out.stderr))
    }
}

fn drain<R: Read + Send + 'static>(pipe: Option<R>) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut pipe) = pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    })
}

fn collect(handle: thread::JoinHandle<Vec<u8>>) -> Vec<u8> {
    handle.join().unwrap_or_default()
}

/// `security -i` splits its input on whitespace and this does no quoting.
fn check_plain(field: &str, value: &str) -> Result<(), CryptoError> {
    if value.is_empty()
        || value
            .chars()
            .any(|c| c.is_whitespace() || c == '"' || c == '\'')
    {
        return Err(CryptoError::Keychain(format!(
            "the keychain {field} must be non-empty and hold no whitespace or quotes"
        )));
    }
    Ok(())
}

fn encode_hex(bytes: &[u8]) -> Zeroizing<String> {
    let mut hex = Zeroizing::new(String::with_capacity(bytes.len() * 2));
    for b in bytes {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

fn decode_hex(text: &str) -> Option<Zeroizing<Vec<u8>>> {
    if text.len() != KEY_LEN * 2 || !text.is_ascii() {
        return None;
    }
    let mut bytes = Zeroizing::new(Vec::with_capacity(KEY_LEN));
    for pair in text.as_bytes().chunks(2) {
        let pair = std::str::from_utf8(pair).ok()?;
        bytes.push(u8::from_str_radix(pair, 16).ok()?);
    }
    Some(bytes)
}

impl KeychainItems for SecurityToolKeychain {
    fn read(
        &self,
        service: &str,
        account: &str,
    ) -> Result<Option<Zeroizing<Vec<u8>>>, CryptoError> {
        let out = self.run(
            &["find-generic-password", "-a", account, "-s", service, "-w"],
            None,
        )?;
        match out.status.code() {
            Some(0) => {
                let text = Zeroizing::new(String::from_utf8_lossy(&out.stdout).into_owned());
                decode_hex(text.trim_end_matches(['\n', '\r']))
                    .map(Some)
                    .ok_or_else(|| {
                        CryptoError::Keychain(format!(
                            "the stored master key is not {} hex characters",
                            KEY_LEN * 2
                        ))
                    })
            }
            Some(ITEM_NOT_FOUND_STATUS) => Ok(None),
            _ => Err(Self::fail("reading the master key", &out)),
        }
    }

    fn add(&self, service: &str, account: &str, secret: &[u8]) -> Result<(), CryptoError> {
        check_plain("service", service)?;
        check_plain("account", account)?;

        let exists = self.run(
            &["find-generic-password", "-a", account, "-s", service],
            None,
        )?;
        match exists.status.code() {
            Some(0) => return Err(CryptoError::KeychainItemExists),
            Some(ITEM_NOT_FOUND_STATUS) => {}
            _ => return Err(Self::fail("looking for the master key", &exists)),
        }

        let hex = encode_hex(secret);
        let command = Zeroizing::new(format!(
            "add-generic-password -a {account} -s {service} -T /usr/bin/security -w {}\n",
            hex.as_str()
        ));
        let added = self.run(&["-i"], Some(command.as_bytes()))?;
        if !added.status.success() {
            // The tool may echo the rejected command, which carries the secret.
            return Err(CryptoError::Keychain(format!(
                "adding the master key failed with {}",
                added.status
            )));
        }

        match self.read(service, account)? {
            Some(stored) if stored.as_slice() == secret => Ok(()),
            _ => Err(CryptoError::Keychain(
                "the master key read back from the keychain differs from the one added".into(),
            )),
        }
    }

    fn remove(&self, service: &str, account: &str) -> Result<(), CryptoError> {
        check_plain("service", service)?;
        check_plain("account", account)?;

        let out = self.run(
            &["delete-generic-password", "-a", account, "-s", service],
            None,
        )?;
        match out.status.code() {
            Some(0) | Some(ITEM_NOT_FOUND_STATUS) => Ok(()),
            _ => Err(Self::fail("removing the master key", &out)),
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;
    use std::sync::OnceLock;

    use super::*;

    /// Exit status of `security find-generic-password` for a missing item
    /// (errSecItemNotFound), confirmed on macOS.
    const NOT_FOUND_STATUS: i32 = 44;
    /// Some other non-zero status, which must not read as "missing".
    const OTHER_FAILURE_STATUS: i32 = 1;
    const CALL_TIMEOUT: Duration = Duration::from_secs(10);
    const SHORT_TIMEOUT: Duration = Duration::from_millis(200);
    /// Slack for spawning and killing the fake on a loaded machine.
    const TIMEOUT_TEST_MARGIN: Duration = Duration::from_secs(3);
    const SERVICE: &str = "liam-test";
    const ACCOUNT: &str = "log-master-key";

    /// A fake `security` that keeps items as files, logs its argv, reads `-i`
    /// commands from stdin, and exits with the status in `missing_status`
    /// (default 44) for a missing item. A `tamper` file makes `add` store zeros.
    /// A `sleep` file holds seconds to hang for, a `bad_reply` file replaces what
    /// `find -w` prints, and an `echo_stdin_fail` file makes `-i` echo its input
    /// line to stderr and exit 1.
    const FAKE_SECURITY: &str = r#"#!/bin/sh
DIR="$(dirname "$0")"
echo "$@" >> "$DIR/argv.log"
if [ -f "$DIR/sleep" ]; then exec sleep "$(cat "$DIR/sleep")"; fi
run() {
  op=$1; shift
  acct=; svc=; want=0; secret=
  while [ $# -gt 0 ]; do
    case $1 in
      -a) acct=$2; shift 2 ;;
      -s) svc=$2; shift 2 ;;
      -T) shift 2 ;;
      -w) if [ "$op" = add-generic-password ]; then secret=$2; shift 2; else want=1; shift; fi ;;
      *) shift ;;
    esac
  done
  f="$DIR/items/$svc.$acct"
  case $op in
    find-generic-password)
      if [ ! -f "$f" ]; then
        return "$(cat "$DIR/missing_status" 2>/dev/null || echo 44)"
      fi
      if [ $want = 1 ]; then
        if [ -f "$DIR/bad_reply" ]; then cat "$DIR/bad_reply"; else cat "$f"; fi
      fi
      return 0 ;;
    add-generic-password)
      if [ -f "$DIR/tamper" ]; then printf '%064d\n' 0 > "$f"; else printf '%s\n' "$secret" > "$f"; fi
      return 0 ;;
    delete-generic-password)
      if [ ! -f "$f" ]; then return 44; fi
      rm "$f"; return 0 ;;
  esac
  return 2
}
if [ "$1" = "-i" ]; then
  while read -r line; do
    if [ -f "$DIR/echo_stdin_fail" ]; then echo "$line" >&2; exit 1; fi
    set -- $line
    run "$@"
  done
  exit 0
fi
run "$@"
exit $?
"#;

    struct Fake {
        dir: tempfile::TempDir,
        keychain: SecurityToolKeychain,
    }

    /// The fake script, written once per test process. Writing a fresh
    /// executable per test raced other tests' forks on Linux: a child forked
    /// while the file was open for writing made the exec fail with ETXTBSY.
    fn shared_script() -> &'static Path {
        static SCRIPT: OnceLock<tempfile::TempDir> = OnceLock::new();
        SCRIPT
            .get_or_init(|| {
                let dir = tempfile::tempdir().expect("script dir");
                let script = dir.path().join("security");
                fs::write(&script, FAKE_SECURITY).expect("write fake");
                fs::set_permissions(&script, fs::Permissions::from_mode(0o755))
                    .expect("chmod fake");
                dir
            })
            .path()
    }

    impl Fake {
        fn new() -> Self {
            let dir = tempfile::tempdir().expect("temp dir");
            fs::create_dir(dir.path().join("items")).expect("items dir");
            let program = dir.path().join("security");
            std::os::unix::fs::symlink(shared_script().join("security"), &program)
                .expect("link fake");
            let keychain = SecurityToolKeychain::new(program, CALL_TIMEOUT);
            Self { dir, keychain }
        }

        fn path(&self) -> &Path {
            self.dir.path()
        }

        fn argv_log(&self) -> String {
            fs::read_to_string(self.path().join("argv.log")).unwrap_or_default()
        }
    }

    fn secret() -> [u8; 32] {
        std::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(0xa5))
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn add_then_read_returns_the_same_bytes() {
        // Arrange
        let fake = Fake::new();
        let key = secret();

        // Act
        fake.keychain.add(SERVICE, ACCOUNT, &key).expect("add");
        let read = fake.keychain.read(SERVICE, ACCOUNT).expect("read");

        // Assert
        assert_eq!(read.as_deref().map(Vec::as_slice), Some(key.as_slice()));
    }

    #[test]
    fn read_of_a_missing_item_is_none_on_the_not_found_status() {
        // Arrange
        let fake = Fake::new();
        fs::write(
            fake.path().join("missing_status"),
            NOT_FOUND_STATUS.to_string(),
        )
        .unwrap();

        // Act
        let read = fake.keychain.read(SERVICE, ACCOUNT);

        // Assert
        assert!(matches!(read, Ok(None)), "got {read:?}");
    }

    #[test]
    fn read_with_another_failure_status_is_an_error() {
        // Arrange
        let fake = Fake::new();
        fs::write(
            fake.path().join("missing_status"),
            OTHER_FAILURE_STATUS.to_string(),
        )
        .unwrap();

        // Act
        let read = fake.keychain.read(SERVICE, ACCOUNT);

        // Assert
        assert!(read.is_err(), "got {read:?}");
    }

    #[test]
    fn a_second_add_reports_the_item_exists() {
        // Arrange
        let fake = Fake::new();
        fake.keychain
            .add(SERVICE, ACCOUNT, &secret())
            .expect("first add");

        // Act
        let again = fake.keychain.add(SERVICE, ACCOUNT, &[9u8; 32]);

        // Assert
        assert!(
            matches!(again, Err(CryptoError::KeychainItemExists)),
            "got {again:?}"
        );
    }

    #[test]
    fn an_add_whose_read_back_differs_is_an_error() {
        // Arrange
        let fake = Fake::new();
        fs::write(fake.path().join("tamper"), "").unwrap();

        // Act
        let added = fake.keychain.add(SERVICE, ACCOUNT, &secret());

        // Assert
        assert!(added.is_err(), "got {added:?}");
    }

    #[test]
    fn the_secret_never_appears_in_the_argv_log() {
        // Arrange
        let fake = Fake::new();
        let key = secret();

        // Act
        fake.keychain.add(SERVICE, ACCOUNT, &key).expect("add");
        fake.keychain.read(SERVICE, ACCOUNT).expect("read");

        // Assert
        let log = fake.argv_log();
        assert!(!log.is_empty(), "the fake was never run");
        assert!(!log.contains(&hex(&key)), "the secret reached argv");
    }

    #[test]
    fn remove_of_a_missing_item_is_ok() {
        // Arrange
        let fake = Fake::new();

        // Act
        let removed = fake.keychain.remove(SERVICE, ACCOUNT);

        // Assert
        assert!(removed.is_ok(), "got {removed:?}");
    }

    #[test]
    fn remove_of_an_existing_item_deletes_it() {
        // Arrange
        let fake = Fake::new();
        fake.keychain.add(SERVICE, ACCOUNT, &secret()).expect("add");

        // Act
        let removed = fake.keychain.remove(SERVICE, ACCOUNT);
        let read = fake.keychain.read(SERVICE, ACCOUNT);

        // Assert
        assert!(removed.is_ok(), "got {removed:?}");
        assert!(matches!(read, Ok(None)), "got {read:?}");
    }

    #[test]
    fn a_call_that_outlasts_the_timeout_is_killed_with_a_prompt_hint() {
        // Arrange
        let mut fake = Fake::new();
        fs::write(fake.path().join("sleep"), "30").unwrap();
        fake.keychain.timeout = SHORT_TIMEOUT;

        // Act
        let started = Instant::now();
        let read = fake.keychain.read(SERVICE, ACCOUNT);
        let elapsed = started.elapsed();

        // Assert
        let text = format!("{read:?}");
        assert!(read.is_err(), "got {text}");
        assert!(
            text.contains("prompt") && text.contains("locked"),
            "got {text}"
        );
        assert!(
            elapsed < SHORT_TIMEOUT + TIMEOUT_TEST_MARGIN,
            "took {elapsed:?}"
        );
    }

    #[test]
    fn a_program_that_cannot_start_is_a_keychain_error() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let keychain = SecurityToolKeychain::new(dir.path().join("no-such-security"), CALL_TIMEOUT);

        // Act
        let read = keychain.read(SERVICE, ACCOUNT);

        // Assert
        let text = format!("{read:?}");
        assert!(text.contains("could not start the security tool"), "{text}");
    }

    #[test]
    fn a_tool_that_closes_its_stdin_early_fails_the_write() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let program = dir.path().join("security");
        fs::write(&program, "#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
        let keychain = SecurityToolKeychain::new(program, CALL_TIMEOUT);
        let input = vec![b'x'; 4 * 1024 * 1024];

        // Act
        let result = keychain.run(&["-i"], Some(&input));

        // Assert
        let text = result
            .err()
            .map(|error| error.to_string())
            .unwrap_or_default();
        assert!(
            text.contains("could not write to the security tool"),
            "{text}"
        );
    }

    #[test]
    fn an_add_or_remove_with_whitespace_in_a_field_is_refused_before_running_the_tool() {
        // Arrange
        let fake = Fake::new();

        // Act
        let add = fake.keychain.add("bad service", ACCOUNT, &secret());
        let remove = fake.keychain.remove(SERVICE, "bad account");

        // Assert
        assert!(add.is_err(), "got {add:?}");
        assert!(remove.is_err(), "got {remove:?}");
        assert_eq!(fake.argv_log(), "");
    }

    #[test]
    fn a_malformed_hex_reply_is_an_error() {
        // Arrange
        let fake = Fake::new();
        fake.keychain.add(SERVICE, ACCOUNT, &secret()).expect("add");
        fs::write(fake.path().join("bad_reply"), "ab".repeat(31) + "a\n").unwrap();

        // Act
        let read = fake.keychain.read(SERVICE, ACCOUNT);

        // Assert
        assert!(read.is_err(), "got {read:?}");
    }

    #[test]
    fn a_failed_add_does_not_leak_the_secret_through_stderr() {
        // Arrange
        let fake = Fake::new();
        fs::write(fake.path().join("echo_stdin_fail"), "").unwrap();
        let key = secret();

        // Act
        let added = fake.keychain.add(SERVICE, ACCOUNT, &key);

        // Assert
        let text = format!("{added:?}");
        assert!(added.is_err(), "got {text}");
        assert!(!text.contains(&hex(&key)), "the secret reached the error");
    }

    /// Removes the item when dropped, so a failed run leaves nothing behind.
    #[cfg(target_os = "macos")]
    struct RemoveOnDrop<'a> {
        keychain: &'a SecurityToolKeychain,
        service: String,
    }

    #[cfg(target_os = "macos")]
    impl Drop for RemoveOnDrop<'_> {
        fn drop(&mut self) {
            let _ = self.keychain.remove(&self.service, ACCOUNT);
        }
    }

    /// The one check against the real login keychain. It is ignored so a plain
    /// test run never touches it; the keychain workflow runs it by hand.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "uses the real macOS login keychain; run by the keychain workflow"]
    fn the_real_security_tool_stores_and_removes_an_item() {
        // Arrange
        let keychain = SecurityToolKeychain::new(SECURITY_TOOL.into(), DEFAULT_TIMEOUT);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let service = format!("liam-test-{}-{nanos}", std::process::id());
        let _cleanup = RemoveOnDrop {
            keychain: &keychain,
            service: service.clone(),
        };

        // Act
        keychain.add(&service, ACCOUNT, &secret()).expect("add");
        let stored = keychain.read(&service, ACCOUNT).expect("read stored");
        keychain.remove(&service, ACCOUNT).expect("remove");
        let gone = keychain.read(&service, ACCOUNT).expect("read gone");

        // Assert
        assert_eq!(stored.expect("stored").as_slice(), secret().as_slice());
        assert!(gone.is_none());
    }
}
