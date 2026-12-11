// SPDX-License-Identifier: Apache-2.0
//! `packaging/install.sh` as `curl | sh` would run it: against a local file
//! server, stub binaries, a stub `uname` and a scratch home, so what it
//! downloads, verifies and asks `liam setup` to do is checked without
//! installing anything real or touching the network.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// A stub that appends its arguments to a call log and succeeds.
const STUB: &str = "#!/bin/sh\necho \"$(basename \"$0\") $*\" >> \"$CALL_LOG\"\n";
const REPO: &str = "/protocortex/liam/releases";

fn script() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packaging/install.sh")
}

fn write_executable(path: &Path, body: &str) {
    std::fs::write(path, body).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

fn asset(tag: &str) -> String {
    format!("liam-{tag}-aarch64-apple-darwin-netinstall.tar.gz")
}

/// A gzipped tarball whose root holds the stub `liam` and `liamd`.
fn tarball(dir: &Path) -> Vec<u8> {
    let root = dir.join("tarball-root");
    std::fs::create_dir(&root).unwrap();
    for binary in ["liamd", "liam"] {
        write_executable(&root.join(binary), STUB);
    }
    let out = dir.join("release.tar.gz");
    let status = Command::new("tar")
        .arg("-czf")
        .arg(&out)
        .arg("-C")
        .arg(&root)
        .args(["liam", "liamd"])
        .status()
        .unwrap();
    assert!(status.success());
    std::fs::read(out).unwrap()
}

fn sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Serves `routes` over HTTP on 127.0.0.1 until the test process exits and
/// returns the base URL. Unknown paths get a 404.
fn serve(routes: HashMap<String, Vec<u8>>, redirects: HashMap<String, String>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let location_base = base.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut request = String::new();
            let _ = BufReader::new(&stream).read_line(&mut request);
            let mut parts = request.split_whitespace();
            let method = parts.next().unwrap_or("");
            let path = parts.next().unwrap_or("");
            let head = if let Some(tag) = redirects.get(path) {
                format!(
                    "HTTP/1.1 302 Found\r\nLocation: {location_base}{REPO}/tag/{tag}\r\n\
                     Content-Length: 0\r\nConnection: close\r\n\r\n"
                )
            } else if let Some(body) = routes.get(path) {
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                if method != "HEAD" {
                    let _ = stream.write_all(body);
                }
                continue;
            } else {
                "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    .to_string()
            };
            let _ = stream.write_all(head.as_bytes());
        }
    });
    base
}

/// What a published release looks like to the server.
struct Release {
    tag: &'static str,
    /// Checksum written to `SHA256SUMS`; `None` means the correct one.
    sum_override: Option<String>,
    /// Whether `/releases/latest` redirects to this tag.
    latest: bool,
}

impl Release {
    fn good(tag: &'static str) -> Self {
        Self {
            tag,
            sum_override: None,
            latest: true,
        }
    }
}

struct Sandbox {
    dir: tempfile::TempDir,
    base: String,
}

impl Sandbox {
    fn new(release: &Release) -> Self {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("home")).unwrap();
        std::fs::create_dir(dir.path().join("stubs")).unwrap();
        let bytes = tarball(dir.path());
        let sum = release
            .sum_override
            .clone()
            .unwrap_or_else(|| sha256(&bytes));
        let name = asset(release.tag);
        let sums = format!(
            "{}  liam-other-asset.tar.gz\n{sum}  {name}\n",
            "0".repeat(64)
        );
        let mut routes = HashMap::new();
        routes.insert(format!("{REPO}/download/{}/{name}", release.tag), bytes);
        routes.insert(
            format!("{REPO}/download/{}/SHA256SUMS", release.tag),
            sums.into_bytes(),
        );
        let mut redirects = HashMap::new();
        if release.latest {
            redirects.insert(format!("{REPO}/latest"), release.tag.to_string());
        }
        let base = serve(routes, redirects);
        let sandbox = Self { dir, base };
        sandbox.stub_uname("Darwin", "arm64");
        sandbox
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn install_dir(&self) -> PathBuf {
        self.path("bin")
    }

    fn stub_uname(&self, system: &str, machine: &str) {
        write_executable(
            &self.path("stubs/uname"),
            &format!("#!/bin/sh\ncase \"$1\" in -m) echo {machine} ;; *) echo {system} ;; esac\n"),
        );
    }

    fn stub_brew_managing_liam(&self) {
        write_executable(&self.path("stubs/brew"), "#!/bin/sh\nexit 0\n");
    }

    fn command(&self, script: &Path) -> Command {
        let mut command = self.sh();
        command.arg(script);
        command
    }

    fn sh(&self) -> Command {
        let mut command = Command::new("sh");
        command
            .env("HOME", self.path("home"))
            .env("CALL_LOG", self.path("calls.log"))
            .env("LIAM_BASE_URL", &self.base)
            .env("LIAM_INSTALL_DIR", self.install_dir())
            .env_remove("LIAM_VERSION")
            // Stubs first, then only the system tools: keeps a real Homebrew
            // out of the way.
            .env(
                "PATH",
                format!(
                    "{}:/usr/bin:/bin:/usr/sbin:/sbin",
                    self.path("stubs").display()
                ),
            );
        command
    }

    fn run(&self, extra: &[&str]) -> Output {
        self.command(&script()).args(extra).output().unwrap()
    }

    fn calls(&self) -> Vec<String> {
        std::fs::read_to_string(self.path("calls.log"))
            .unwrap_or_default()
            .lines()
            .map(str::to_owned)
            .collect()
    }

    fn installed_anything(&self) -> bool {
        self.install_dir().join("liam").exists() || self.install_dir().join("liamd").exists()
    }
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn install_downloads_latest_and_hands_the_rest_to_setup() {
    // Arrange
    let sandbox = Sandbox::new(&Release::good("v0.2.0"));

    // Act
    let output = sandbox.run(&[]);

    // Assert
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(
        sandbox.calls(),
        [format!(
            "liam setup --receipt script --bin-dir {}",
            sandbox.install_dir().display()
        )]
    );
    assert!(sandbox.install_dir().join("liamd").is_file());
    assert!(sandbox.install_dir().join("liam").is_file());
}

#[test]
fn skip_models_passes_no_model_to_setup() {
    // Arrange
    let sandbox = Sandbox::new(&Release::good("v0.2.0"));

    // Act
    let output = sandbox.run(&["--skip-models"]);

    // Assert
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(
        sandbox.calls(),
        [format!(
            "liam setup --receipt script --bin-dir {} --no-model",
            sandbox.install_dir().display()
        )]
    );
}

#[test]
fn with_models_passes_with_model_to_setup() {
    // Arrange
    let sandbox = Sandbox::new(&Release::good("v0.2.0"));

    // Act
    let output = sandbox.run(&["--with-model"]);

    // Assert
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(
        sandbox.calls(),
        [format!(
            "liam setup --receipt script --bin-dir {} --with-model",
            sandbox.install_dir().display()
        )]
    );
}

#[test]
fn with_model_and_skip_models_together_are_refused_before_anything_is_installed() {
    // Arrange
    let sandbox = Sandbox::new(&Release::good("v0.2.0"));

    // Act
    let output = sandbox.run(&["--with-model", "--skip-models"]);

    // Assert
    assert_eq!(output.status.code(), Some(2), "{}", stderr(&output));
    assert!(!sandbox.installed_anything());
    assert!(sandbox.calls().is_empty());
}

#[test]
fn install_leaves_the_home_to_setup_and_never_writes_the_config_or_the_job() {
    // Arrange
    let sandbox = Sandbox::new(&Release::good("v0.2.0"));

    // Act
    let output = sandbox.run(&[]);

    // Assert
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(!sandbox.path("home/.liam").exists());
    assert!(!sandbox.path("home/Library").exists());
}

#[test]
fn a_checksum_mismatch_stops_before_installing_anything() {
    // Arrange
    let sandbox = Sandbox::new(&Release {
        sum_override: Some("f".repeat(64)),
        ..Release::good("v0.2.0")
    });

    // Act
    let output = sandbox.run(&[]);

    // Assert
    assert!(!output.status.success());
    assert!(!sandbox.installed_anything());
    assert!(sandbox.calls().is_empty());
}

#[test]
fn a_truncated_script_installs_nothing_and_runs_nothing() {
    // Arrange
    let sandbox = Sandbox::new(&Release::good("v0.2.0"));
    let full = std::fs::read(script()).unwrap();
    // Cut inside `main`, after the download, so the function never closes.
    let cut = String::from_utf8_lossy(&full)
        .find("tar -xzf")
        .expect("the script unpacks the tarball");
    let truncated = sandbox.path("truncated.sh");
    std::fs::write(&truncated, &full[..cut]).unwrap();

    // Act
    let output = sandbox.command(&truncated).output().unwrap();

    // Assert
    assert!(!output.status.success());
    assert!(!sandbox.installed_anything());
    assert!(sandbox.calls().is_empty());
}

#[test]
fn a_homebrew_managed_liam_is_refused_with_brew_guidance() {
    // Arrange
    let sandbox = Sandbox::new(&Release::good("v0.2.0"));
    sandbox.stub_brew_managing_liam();

    // Act
    let output = sandbox.run(&[]);

    // Assert
    assert!(!output.status.success());
    let message = stderr(&output);
    assert!(message.contains("brew upgrade liam"), "{message}");
    assert!(message.contains("brew uninstall liam"), "{message}");
    assert!(!sandbox.installed_anything());
}

#[test]
fn liam_version_picks_that_versions_asset_with_or_without_the_v() {
    for requested in ["0.3.0", "v0.3.0"] {
        // Arrange
        let sandbox = Sandbox::new(&Release {
            latest: false,
            ..Release::good("v0.3.0")
        });

        // Act
        let output = sandbox
            .command(&script())
            .env("LIAM_VERSION", requested)
            .output()
            .unwrap();

        // Assert
        assert!(output.status.success(), "{requested}: {}", stderr(&output));
        assert!(sandbox.install_dir().join("liam").is_file());
    }
}

#[test]
fn anything_but_darwin_arm64_is_refused() {
    for (system, machine) in [("Linux", "arm64"), ("Darwin", "x86_64")] {
        // Arrange
        let sandbox = Sandbox::new(&Release::good("v0.2.0"));
        sandbox.stub_uname(system, machine);

        // Act
        let output = sandbox.run(&[]);

        // Assert
        assert!(!output.status.success(), "{system}/{machine}");
        assert!(
            stderr(&output).contains("Apple Silicon"),
            "{system}/{machine}"
        );
        assert!(!sandbox.installed_anything());
    }
}

#[test]
fn an_install_dir_off_the_path_gets_a_warning_with_the_line_to_add() {
    // Arrange
    let sandbox = Sandbox::new(&Release::good("v0.2.0"));

    // Act
    let output = sandbox.run(&[]);

    // Assert
    let message = stderr(&output);
    assert!(
        message.contains(&format!(
            "export PATH=\"{}:$PATH\"",
            sandbox.install_dir().display()
        )),
        "{message}"
    );
}

#[test]
fn a_version_below_the_floor_is_refused_before_any_download() {
    for requested in ["0.1.1", "v0.1.9", "0.1.12"] {
        // Arrange
        let sandbox = Sandbox::new(&Release {
            latest: false,
            ..Release::good("v0.1.1")
        });

        // Act
        let output = sandbox
            .command(&script())
            .env("LIAM_VERSION", requested)
            .output()
            .unwrap();

        // Assert
        assert!(!output.status.success(), "{requested}");
        let message = stderr(&output);
        assert!(message.contains("0.2.0"), "{requested}: {message}");
        assert!(
            !message.contains("installing liam"),
            "{requested}: {message}"
        );
        assert!(!sandbox.installed_anything(), "{requested}");
    }
}

#[test]
fn the_floor_version_itself_installs() {
    // Arrange
    let sandbox = Sandbox::new(&Release {
        latest: false,
        ..Release::good("v0.2.0")
    });

    // Act
    let output = sandbox
        .command(&script())
        .env("LIAM_VERSION", "0.2.0")
        .output()
        .unwrap();

    // Assert
    assert!(output.status.success(), "{}", stderr(&output));
}

#[test]
fn the_script_runs_when_piped_into_sh_the_way_curl_pipes_it() {
    // Arrange
    let sandbox = Sandbox::new(&Release::good("v0.2.0"));
    let mut child = sandbox
        .sh()
        .args(["-s", "--", "--skip-models"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let source = std::fs::read(script()).unwrap();

    // Act
    child.stdin.take().unwrap().write_all(&source).unwrap();
    let output = child.wait_with_output().unwrap();

    // Assert
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(
        sandbox.calls(),
        [format!(
            "liam setup --receipt script --bin-dir {} --no-model",
            sandbox.install_dir().display()
        )]
    );
}
