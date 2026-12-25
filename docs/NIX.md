# Nix and NixOS

The flake supports `x86_64-linux` with NVIDIA GPUs. Install Nix with flakes
enabled (`experimental-features = nix-command flakes`). On NixOS, configure the
matching NVIDIA kernel driver and `hardware.graphics.enable` normally. Seppia
does not install or select a kernel driver, and does not require `nix-ld`.
The host driver must be visible at `/run/opengl-driver/lib` on NixOS.
When using Nix on another Linux distribution, ensure its host NVIDIA driver
libraries are on `LD_LIBRARY_PATH` if they are not otherwise discoverable.

Check `nvidia-smi` first. CUDA 13.4 is recommended (driver CUDA 13.0+, R580+);
CUDA 12.8 is the compatibility option (driver CUDA 12.8+, R570+).
CUDA toolkit libraries are supplied by the package, not the host driver.
The Seppia license and NVIDIA CUDA license terms still apply.

## Packages

Run the following commands in a checkout of this repository. Use `nix run` for
temporary execution or `nix profile install` for persistent installation:

~~~sh
# Fast installation: fixed, official pinned release archive (CUDA 13.4).
nix run .#seppia-bin-cu134 -- doctor
nix profile install .#seppia-bin-cu134

# Compatibility release.
nix run .#seppia-bin-cu128 -- doctor

# Compile the current checkout, using pinned CUDA 13.4 or 12.8.
nix build .#seppia
nix build .#seppia-cu128
./result/bin/seppia --help

# Example inference server.
nix run .#seppia-bin-cu134 -- serve /data/models/Qwen4-35B-A3B --port 18080
~~~

| Attribute | Contents |
| --- | --- |
| `default`, `seppia`, `seppia-cu134` | Source build, CUDA 13.4 |
| `seppia-cu128` | Source build, CUDA 12.8 |
| `seppia-bin-cu134`, `seppia-bin-cu128` | Official pinned release binaries, SHA-256 pinned |
| `seppia-sm86`, `seppia-cu128-sm86` | Source builds for RTX 3090 / Ampere only |

Source production packages build `sm_86`, `sm_89`, and `sm_120` (with Seppia's
architecture-specific paths where supported). To build only selected architectures,
override the source derivation in your own flake:

~~~nix
seppia.packages.x86_64-linux.seppia.override {
  cudaArchitectures = [ "86" "89" ];
}
~~~

The prebuilt packages intentionally track a fixed upstream release, not the
moving source checkout. The official binary archives are CLI-only (the SDK
headers are not included); use a source package for the installed C++ SDK.
The version and both archive hashes live in `nix/release.json`. Nix verifies
the SHA-256 of each download; `flake.lock` fixes the nixpkgs dependency
revision (and thus the source-build toolkit).

### Automatic binary release updates

The **Update Nix binary release** workflow checks the official upstream
latest stable release at 17 minutes past every hour and on manual dispatch
from the default branch. It also listens for release publication in the
same repository (not releases in other repositories; polling covers forks
and releases published using `GITHUB_TOKEN`).

The updater accepts only stable, newer version tags with both uploaded
CUDA archives and valid GitHub-provided SHA-256 digests. It refuses
downgrades, missing assets and changed hashes for an already pinned version.
Both hashes and the version are written together. If nothing changed, it
does not rebuild or publish a PR.

For a new release, CI downloads and checks both pinned archives, verifies
the reported CLI version and runs the existing smoke tests in a read-only
job. A separate write-enabled job re-fetches the release, verifies that the
base commit and manifest match the tested ones and opens or updates a PR
from `automation/nix-release` to the default branch. It never auto-merges.
The repository must allow GitHub Actions to create pull requests (Settings →
Actions → General → Workflow permissions). GitHub may require a maintainer
to approve workflows on bot-created PRs; the two binary checks already run
before publication. Scheduled workflows require this workflow on the
default branch and may need to be enabled on forks.

To update the manifest manually in a checkout:
~~~sh
python3 scripts/update_nix_release.py
python3 scripts/test_update_nix_release.py
nix build .#checks.x86_64-linux.binary-cu128 .#checks.x86_64-linux.binary-cu134 -L
~~~

## NixOS service

Import the flake's `nixosModules.default` into your NixOS configuration.
For example, with a local checkout at `/home/user/seppia`:

~~~nix
{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  inputs.seppia.url = "path:/home/user/seppia";

  outputs = { nixpkgs, seppia, ... }: {
    nixosConfigurations.myhost = nixpkgs.lib.nixosSystem {
      system = "x86_64-linux";
      modules = [
        ./configuration.nix
        seppia.nixosModules.default
        {
          services.seppia = {
            enable = true;
            package = seppia.packages.x86_64-linux.seppia-bin-cu134;
            model = "/data/models/Qwen4-35B-A3B";
            host = "127.0.0.1";
            port = 18080;
            device = 0;
            contextSize = 262144;
            extraArgs = [
              "--quant" "kv=fp8"
              "--kv-host-budget" "16gb"
              "--kv-disk" "/data/services/seppia/cache/kv"
              "--kv-disk-budget" "32gb"
            ];
            writablePaths = [ "/data/services/seppia/cache/kv" ];
            # apiKeyFile = "/run/secrets/seppia-api-key";
            # adminApiKeyFile = "/run/secrets/seppia-admin-key";
          };
        }
      ];
    };
  };
}
~~~

Keep the NVIDIA configuration in `configuration.nix`. The service runs as the
dedicated `seppia` user, with `video` and `render` group membership and unlimited
memlock for CUDA pinned host memory. Make sure it can read existing model
files and traverse their parent directories. Additional cache directories must
exist and be writable by the service user; add them to `writablePaths`. Models
and secret files should be runtime string paths outside the Nix store, not Nix
path literals. Use `apiKeyFile` or `adminApiKeyFile` for authentication; systemd
copies them into its protected credentials directory, and only their paths
are passed on the command line. Do not put secrets in Nix option values,
`extraArgs`, or `environment`.

State is stored under `/var/lib/seppia`; the managed cache directory is
`/var/cache/seppia` (Hugging Face and quantization caches). The server binds to
loopback by default. Set `openFirewall = true` explicitly if a TCP port must be
opened; for remote access configure authentication and restrict exposure with
a firewall or reverse proxy. An API key alone does not secure every route.

~~~sh
sudo nixos-rebuild switch --flake .#myhost
sudo systemctl status seppia
sudo journalctl -u seppia -f
curl http://127.0.0.1:18080/v1/models
~~~

## Development and checks

~~~sh
nix develop
cmake --preset sm86
cmake --build --preset sm86 --target seppia

# Evaluate all package and module outputs without compiling CUDA.
nix flake check --no-build --no-update-lock-file
# Run one check or the complete matrix (the latter builds both CUDA variants).
nix build .#checks.x86_64-linux.module -L
nix build .#checks.x86_64-linux.cpu -L
nix build .#checks.x86_64-linux.binary-cu134 -L
nix flake check -L
~~~

The Nix CI workflow checks the flake, the actual generated systemd start
script using a mock executable, the upstream zero-GPU CPU test gate (including
five repetitions of the multithreaded tests and 20 focused repetitions of the
HTTP shutdown and cancellation torture test), the installed C++ SDK consumer, and the
real ELF packages (both prebuilt releases and both CUDA source builds for
`sm_86`). Smoke checks verify CLI startup, CUDA toolkit metadata, L2 capability
metadata and dynamic SQLite loading. These are intentionally GPU-less checks,
not measurements of inference performance or proof of working device access.
The direct-I/O test runs on the Nix build filesystem via
`SEPPIA_TEST_DIRECT_IO_DIR`; this directory must support O_DIRECT.
After installation on NixOS, run `seppia doctor` and a real inference request
on your GPU before relying on the service.
