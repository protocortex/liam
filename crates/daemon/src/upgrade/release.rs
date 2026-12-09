// SPDX-License-Identifier: Apache-2.0
//! Finds the latest liam release, downloads it and checks it against the
//! published checksum. Nothing here touches the installed binaries: the
//! download lands in a staging folder next to them for the swap step.

use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context};
use sha2::{Digest, Sha256};

/// The longest any one request waits to connect or to receive a response.
pub const HTTP_TIMEOUT: Duration = Duration::from_secs(60);

/// Where releases are published.
pub const GITHUB: &str = "https://github.com";

/// Staging folders start with this, so a later run can find the ones a killed
/// upgrade left behind.
pub const STAGING_PREFIX: &str = ".liam-upgrade-";

const RELEASES_PATH: &str = "protocortex/liam/releases";
const CHECKSUMS_ASSET: &str = "SHA256SUMS";

/// How many redirects an asset download follows. GitHub sends one, to its
/// release asset host.
const MAX_ASSET_REDIRECTS: usize = 5;

/// A verified, unpacked release.
#[derive(Debug)]
pub struct Staged {
    pub dir: PathBuf,
    pub liam: PathBuf,
    pub liamd: PathBuf,
}

/// A release host and how long to wait for it.
pub struct ReleaseSource {
    base_url: String,
    timeout: Duration,
}

impl ReleaseSource {
    pub fn github() -> Self {
        Self::new(GITHUB, HTTP_TIMEOUT)
    }

    pub fn new(base_url: impl Into<String>, timeout: Duration) -> Self {
        Self {
            base_url: base_url.into(),
            timeout,
        }
    }

    /// The version of the latest release, without the leading `v`.
    pub fn latest_version(&self) -> anyhow::Result<String> {
        let url = format!("{}/{RELEASES_PATH}/latest", self.base_url);
        let response = self.get(&url, "the latest release")?;
        let location = response
            .headers()
            .get("location")
            .and_then(|value| value.to_str().ok())
            .with_context(|| {
                format!(
                    "{url} did not answer with a redirect (HTTP {}), so the latest release is unknown",
                    response.status()
                )
            })?;
        let (_, tag) = location
            .rsplit_once("/releases/tag/")
            .with_context(|| format!("the latest release redirect {location} names no tag"))?;
        let version = tag.strip_prefix('v').unwrap_or(tag);
        parse_version(version)?;
        Ok(version.to_string())
    }

    /// Downloads and unpacks release `tag` (for example `v0.2.0`) into a new
    /// staging folder inside `dest_dir`. The folder is removed on any failure.
    pub fn download(&self, tag: &str, dest_dir: &Path) -> anyhow::Result<Staged> {
        let dir = create_staging_dir(dest_dir)?;
        self.fetch_into(tag, &dir).inspect_err(|_| {
            let _ = std::fs::remove_dir_all(&dir);
        })
    }

    fn fetch_into(&self, tag: &str, dir: &Path) -> anyhow::Result<Staged> {
        let tarball_name = format!("liam-{tag}-aarch64-apple-darwin-netinstall.tar.gz");
        let tarball = dir.join(&tarball_name);
        self.save_asset(tag, &tarball_name, &tarball)?;

        let sums_path = dir.join(CHECKSUMS_ASSET);
        self.save_asset(tag, CHECKSUMS_ASSET, &sums_path)?;
        let sums = std::fs::read_to_string(&sums_path).context("could not read SHA256SUMS")?;
        let expected = checksum_for(&sums, &tarball_name)?;
        let actual = sha256_hex(&tarball)?;
        if actual != expected {
            bail!("checksum mismatch for {tarball_name}: SHA256SUMS says {expected}, the download is {actual}");
        }

        unpack(&tarball, dir)?;
        let liam = dir.join("liam");
        let liamd = dir.join("liamd");
        for (name, path) in [("liam", &liam), ("liamd", &liamd)] {
            if !path.is_file() {
                bail!("{tarball_name} does not contain {name}");
            }
        }
        Ok(Staged {
            dir: dir.to_path_buf(),
            liam,
            liamd,
        })
    }

    fn save_asset(&self, tag: &str, name: &str, to: &Path) -> anyhow::Result<()> {
        let url = format!("{}/{RELEASES_PATH}/download/{tag}/{name}", self.base_url);
        let response = self.get_following_redirects(&url, name)?;
        match response.status().as_u16() {
            200 => {}
            404 => bail!("release asset {name} was not found (HTTP 404) at {url}"),
            status => bail!("could not download {name}: HTTP {status} from {url}"),
        }
        let mut file = File::create(to).with_context(|| format!("could not create {name}"))?;
        std::io::copy(&mut response.into_body().into_reader(), &mut file)
            .with_context(|| format!("could not download {name} from {url}"))?;
        file.flush()
            .with_context(|| format!("could not write {name}"))
    }

    /// A GET that follows up to `MAX_ASSET_REDIRECTS` redirects, one request at
    /// a time so each target can be checked first.
    fn get_following_redirects(
        &self,
        url: &str,
        what: &str,
    ) -> anyhow::Result<ureq::http::Response<ureq::Body>> {
        let mut current = url.to_string();
        for _ in 0..=MAX_ASSET_REDIRECTS {
            let response = self.get(&current, what)?;
            if !response.status().is_redirection() {
                return Ok(response);
            }
            let location = response
                .headers()
                .get("location")
                .and_then(|value| value.to_str().ok())
                .with_context(|| {
                    format!(
                        "{current} answered HTTP {} without a Location to follow",
                        response.status()
                    )
                })?;
            current = redirect_target(&current, location)?;
        }
        bail!("{what} was redirected more than {MAX_ASSET_REDIRECTS} times, starting at {url}")
    }

    /// One GET that never follows redirects and never turns an HTTP status
    /// into an error, so callers read both.
    fn get(&self, url: &str, what: &str) -> anyhow::Result<ureq::http::Response<ureq::Body>> {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .max_redirects(0)
            .http_status_as_error(false)
            .timeout_connect(Some(self.timeout))
            .timeout_recv_response(Some(self.timeout))
            .timeout_recv_body(Some(self.timeout))
            .build()
            .into();
        agent
            .get(url)
            .call()
            .with_context(|| format!("could not fetch {what} from {url}"))
    }
}

/// The URL a redirect from `from` to `location` points at. A download never
/// drops from https to http, which would expose the release to tampering.
fn redirect_target(from: &str, location: &str) -> anyhow::Result<String> {
    let target = if location.starts_with('/') {
        let (scheme, rest) = from
            .split_once("://")
            .with_context(|| format!("{from} is not an absolute URL"))?;
        let host = rest.split('/').next().unwrap_or(rest);
        format!("{scheme}://{host}{location}")
    } else {
        location.to_string()
    };
    if from.starts_with("https://") && !target.starts_with("https://") {
        bail!("refusing a redirect from https to http: {from} pointed at {target}");
    }
    Ok(target)
}

fn create_staging_dir(dest_dir: &Path) -> anyhow::Result<PathBuf> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    let dir = dest_dir.join(format!("{STAGING_PREFIX}{}-{nanos}", std::process::id()));
    std::fs::create_dir(&dir)
        .with_context(|| format!("could not create the staging folder {}", dir.display()))?;
    Ok(dir)
}

/// The hash `SHA256SUMS` lists for `asset`, in `sha256sum` format.
fn checksum_for(sums: &str, asset: &str) -> anyhow::Result<String> {
    sums.lines()
        .filter_map(|line| line.split_once(char::is_whitespace))
        .find(|(_, name)| name.trim().trim_start_matches('*') == asset)
        .map(|(hash, _)| hash.to_ascii_lowercase())
        .with_context(|| format!("SHA256SUMS has no checksum for {asset}"))
}

fn sha256_hex(path: &Path) -> anyhow::Result<String> {
    let mut file =
        File::open(path).with_context(|| format!("could not open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).context("could not read the download")?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn unpack(tarball: &Path, into: &Path) -> anyhow::Result<()> {
    let output = Command::new("/usr/bin/tar")
        .arg("-xzf")
        .arg(tarball)
        .arg("-C")
        .arg(into)
        .output()
        .context("could not run /usr/bin/tar")?;
    if !output.status.success() {
        bail!(
            "could not unpack the release: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(())
}

fn parse_version(version: &str) -> anyhow::Result<[u64; 3]> {
    let parts: Vec<u64> = version
        .split('.')
        .map(str::parse)
        .collect::<Result<_, _>>()
        .map_err(|_| anyhow::anyhow!("{version:?} is not a version of the form x.y.z"))?;
    parts
        .try_into()
        .map_err(|_| anyhow::anyhow!("{version:?} is not a version of the form x.y.z"))
}

/// Whether `latest` is a newer version than `current`. Both must be `x.y.z`.
pub fn is_newer(latest: &str, current: &str) -> anyhow::Result<bool> {
    Ok(parse_version(latest)? > parse_version(current)?)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::process::Command;
    use std::thread;
    use std::time::Instant;

    use sha2::{Digest, Sha256};

    use super::super::Releases;
    use super::*;

    const SHORT: Duration = Duration::from_millis(300);
    const TAG: &str = "v0.2.0";
    const TARBALL: &str = "liam-v0.2.0-aarch64-apple-darwin-netinstall.tar.gz";

    enum Reply {
        Ok(Vec<u8>),
        Redirect(String),
        /// A bare status line with no body and no headers of its own.
        Status(&'static str),
        Hang,
    }

    /// A one-thread-per-connection HTTP server on 127.0.0.1 that answers from
    /// a fixed route table and 404s everything else.
    fn serve(routes: HashMap<String, Reply>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        thread::spawn(move || {
            let routes = std::sync::Arc::new(routes);
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let routes = routes.clone();
                thread::spawn(move || {
                    let mut request = Vec::new();
                    let mut buf = [0u8; 1024];
                    while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                        match stream.read(&mut buf) {
                            Ok(0) | Err(_) => return,
                            Ok(n) => request.extend_from_slice(&buf[..n]),
                        }
                    }
                    let text = String::from_utf8_lossy(&request);
                    let path = text.split_whitespace().nth(1).unwrap_or("").to_string();
                    let (head, body) = match routes.get(&path) {
                        Some(Reply::Ok(body)) => ("200 OK".to_string(), body.clone()),
                        Some(Reply::Redirect(to)) => {
                            (format!("302 Found\r\nLocation: {to}"), Vec::new())
                        }
                        Some(Reply::Status(line)) => ((*line).to_string(), Vec::new()),
                        Some(Reply::Hang) => {
                            thread::sleep(Duration::from_secs(30));
                            return;
                        }
                        None => ("404 Not Found".to_string(), Vec::new()),
                    };
                    let response = format!(
                        "HTTP/1.1 {head}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(response.as_bytes());
                    let _ = stream.write_all(&body);
                });
            }
        });
        base
    }

    fn latest_route(tag: &str) -> (String, Reply) {
        (
            "/protocortex/liam/releases/latest".to_string(),
            Reply::Redirect(format!(
                "https://github.com/protocortex/liam/releases/tag/{tag}"
            )),
        )
    }

    fn asset_route(name: &str) -> String {
        format!("/protocortex/liam/releases/download/{TAG}/{name}")
    }

    fn tarball(files: &[&str]) -> Vec<u8> {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        std::fs::create_dir(&src).unwrap();
        for name in files {
            std::fs::write(src.join(name), name).unwrap();
        }
        let out = dir.path().join("out.tar.gz");
        let status = Command::new("/usr/bin/tar")
            .arg("-czf")
            .arg(&out)
            .arg("-C")
            .arg(&src)
            .arg(".")
            .status()
            .unwrap();
        assert!(status.success());
        std::fs::read(out).unwrap()
    }

    fn sums_for(tarball: &[u8]) -> Vec<u8> {
        let digest = Sha256::digest(tarball);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        format!("{hex}  {TARBALL}\n").into_bytes()
    }

    fn release_routes(tarball: Vec<u8>, sums: Vec<u8>) -> HashMap<String, Reply> {
        HashMap::from([
            (asset_route(TARBALL), Reply::Ok(tarball)),
            (asset_route("SHA256SUMS"), Reply::Ok(sums)),
        ])
    }

    fn entries(dir: &Path) -> Vec<String> {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn latest_version_is_parsed_from_the_redirect_location() {
        // Arrange
        let base = serve(HashMap::from([latest_route("v0.2.0")]));
        // Act
        let version = ReleaseSource::new(base, SHORT).latest_version().unwrap();
        // Assert
        assert_eq!(version, "0.2.0");
    }

    #[test]
    fn latest_version_without_a_redirect_is_an_error() {
        // Arrange
        let base = serve(HashMap::from([(
            "/protocortex/liam/releases/latest".to_string(),
            Reply::Ok(b"hello".to_vec()),
        )]));
        // Act
        let error = ReleaseSource::new(base, SHORT)
            .latest_version()
            .unwrap_err();
        // Assert
        assert!(format!("{error:#}").contains("redirect"), "{error:#}");
    }

    #[test]
    fn versions_compare_numerically() {
        // Arrange
        let cases = [
            ("0.2.0", "0.1.0", true),
            ("0.10.0", "0.9.0", true),
            ("1.0.0", "0.99.99", true),
            ("0.1.1", "0.1.0", true),
            ("0.1.0", "0.1.0", false),
            ("0.1.0", "0.2.0", false),
        ];
        for (latest, current, expected) in cases {
            // Act
            let newer = is_newer(latest, current).unwrap();
            // Assert
            assert_eq!(newer, expected, "{latest} vs {current}");
        }
    }

    #[test]
    fn a_version_that_is_not_x_y_z_is_an_error() {
        // Arrange, Act
        let result = is_newer("latest", "0.1.0");
        // Assert
        assert!(result.is_err());
    }

    #[test]
    fn a_good_release_is_unpacked_into_a_staging_folder_inside_dest() {
        // Arrange
        let tar = tarball(&["liam", "liamd"]);
        let base = serve(release_routes(tar.clone(), sums_for(&tar)));
        let dest = tempfile::tempdir().unwrap();
        // Act
        let staged = ReleaseSource::new(base, SHORT)
            .download(TAG, dest.path())
            .unwrap();
        // Assert
        assert!(staged.dir.starts_with(dest.path()));
        assert!(staged
            .dir
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with(STAGING_PREFIX));
        assert_eq!(std::fs::read_to_string(&staged.liam).unwrap(), "liam");
        assert_eq!(std::fs::read_to_string(&staged.liamd).unwrap(), "liamd");
    }

    #[test]
    fn a_checksum_mismatch_is_refused_and_the_staging_folder_removed() {
        // Arrange
        let tar = tarball(&["liam", "liamd"]);
        let base = serve(release_routes(tar, sums_for(b"something else")));
        let dest = tempfile::tempdir().unwrap();
        // Act
        let error = ReleaseSource::new(base, SHORT)
            .download(TAG, dest.path())
            .unwrap_err();
        // Assert
        assert!(format!("{error:#}").contains("checksum"), "{error:#}");
        assert!(entries(dest.path()).is_empty());
    }

    #[test]
    fn a_missing_asset_names_the_asset_and_leaves_no_staging_folder() {
        // Arrange
        let base = serve(HashMap::new());
        let dest = tempfile::tempdir().unwrap();
        // Act
        let error = ReleaseSource::new(base, SHORT)
            .download(TAG, dest.path())
            .unwrap_err();
        // Assert
        let message = format!("{error:#}");
        assert!(
            message.contains(TARBALL) && message.contains("404"),
            "{message}"
        );
        assert!(entries(dest.path()).is_empty());
    }

    #[test]
    fn the_github_source_points_at_github() {
        // Arrange
        let source = ReleaseSource::github();

        // Act
        let base_url = source.base_url;

        // Assert
        assert_eq!(base_url, GITHUB);
    }

    #[test]
    fn the_releases_trait_looks_up_and_downloads_through_the_source() {
        // Arrange
        let tar = tarball(&["liam", "liamd"]);
        let mut routes = release_routes(tar.clone(), sums_for(&tar));
        routes.extend([latest_route(TAG)]);
        let source = ReleaseSource::new(serve(routes), SHORT);
        let dest = tempfile::tempdir().unwrap();
        let releases: &dyn Releases = &source;

        // Act
        let version = releases.latest_version().unwrap();
        let staged = releases.download(TAG, dest.path()).unwrap();

        // Assert
        assert_eq!(version, "0.2.0");
        assert_eq!(std::fs::read_to_string(staged.liam).unwrap(), "liam");
    }

    #[test]
    fn an_unexpected_status_names_the_asset_and_the_status() {
        // Arrange
        let base = serve(HashMap::from([(
            asset_route(TARBALL),
            Reply::Status("500 Internal Server Error"),
        )]));
        let dest = tempfile::tempdir().unwrap();

        // Act
        let error = ReleaseSource::new(base, SHORT)
            .download(TAG, dest.path())
            .unwrap_err();

        // Assert
        let message = format!("{error:#}");
        assert!(
            message.contains(TARBALL) && message.contains("HTTP 500"),
            "{message}"
        );
        assert!(entries(dest.path()).is_empty());
    }

    #[test]
    fn a_redirect_without_a_location_is_refused() {
        // Arrange
        let base = serve(HashMap::from([(
            asset_route(TARBALL),
            Reply::Status("302 Found"),
        )]));
        let dest = tempfile::tempdir().unwrap();

        // Act
        let error = ReleaseSource::new(base, SHORT)
            .download(TAG, dest.path())
            .unwrap_err();

        // Assert
        let message = format!("{error:#}");
        assert!(message.contains("without a Location"), "{message}");
        assert!(entries(dest.path()).is_empty());
    }

    #[test]
    fn a_tarball_that_cannot_be_unpacked_is_refused_and_leaves_nothing() {
        // Arrange
        let not_a_tarball = b"definitely not gzip".to_vec();
        let base = serve(release_routes(
            not_a_tarball.clone(),
            sums_for(&not_a_tarball),
        ));
        let dest = tempfile::tempdir().unwrap();

        // Act
        let error = ReleaseSource::new(base, SHORT)
            .download(TAG, dest.path())
            .unwrap_err();

        // Assert
        let message = format!("{error:#}");
        assert!(message.contains("could not unpack"), "{message}");
        assert!(entries(dest.path()).is_empty());
    }

    #[test]
    fn a_tarball_without_liamd_is_refused() {
        // Arrange
        let tar = tarball(&["liam"]);
        let base = serve(release_routes(tar.clone(), sums_for(&tar)));
        let dest = tempfile::tempdir().unwrap();
        // Act
        let error = ReleaseSource::new(base, SHORT)
            .download(TAG, dest.path())
            .unwrap_err();
        // Assert
        assert!(format!("{error:#}").contains("liamd"), "{error:#}");
        assert!(entries(dest.path()).is_empty());
    }

    #[test]
    fn a_server_that_never_answers_fails_within_the_timeout_and_leaves_nothing() {
        // Arrange
        let base = serve(HashMap::from([(asset_route(TARBALL), Reply::Hang)]));
        let dest = tempfile::tempdir().unwrap();
        let started = Instant::now();
        // Act
        let result = ReleaseSource::new(base, SHORT).download(TAG, dest.path());
        // Assert
        assert!(result.is_err());
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(entries(dest.path()).is_empty());
    }

    #[test]
    fn an_asset_served_through_a_redirect_is_downloaded_and_verified() {
        // Arrange
        let tar = tarball(&["liam", "liamd"]);
        let mut routes = release_routes(tar.clone(), sums_for(&tar));
        routes.insert("/cdn/tarball".to_string(), Reply::Ok(tar));
        routes.insert(
            asset_route(TARBALL),
            Reply::Redirect("/cdn/tarball".to_string()),
        );
        let base = serve(routes);
        let dest = tempfile::tempdir().unwrap();
        // Act
        let staged = ReleaseSource::new(base, SHORT)
            .download(TAG, dest.path())
            .unwrap();
        // Assert
        assert_eq!(std::fs::read_to_string(&staged.liam).unwrap(), "liam");
    }

    #[test]
    fn a_redirect_loop_gives_up_and_leaves_no_staging_folder() {
        // Arrange
        let base = serve(HashMap::from([(
            asset_route(TARBALL),
            Reply::Redirect(asset_route(TARBALL)),
        )]));
        let dest = tempfile::tempdir().unwrap();
        // Act
        let error = ReleaseSource::new(base, SHORT)
            .download(TAG, dest.path())
            .unwrap_err();
        // Assert
        assert!(format!("{error:#}").contains("redirect"), "{error:#}");
        assert!(entries(dest.path()).is_empty());
    }

    #[test]
    fn a_redirect_from_https_to_http_is_refused() {
        // Arrange
        let from = "https://github.com/protocortex/liam/releases/download/v0.2.0/x";
        // Act
        let error = redirect_target(from, "http://example.com/x").unwrap_err();
        // Assert
        assert!(format!("{error:#}").contains("https to http"), "{error:#}");
    }

    #[test]
    fn redirect_targets_may_be_absolute_urls_or_absolute_paths() {
        // Arrange
        let from = "https://github.com/a/b";
        // Act
        let absolute = redirect_target(from, "https://cdn.example.com/c").unwrap();
        let path = redirect_target(from, "/c/d").unwrap();
        // Assert
        assert_eq!(absolute, "https://cdn.example.com/c");
        assert_eq!(path, "https://github.com/c/d");
    }
}
