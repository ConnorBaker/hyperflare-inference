{
  nixpkgs,
  system,
  src,
  recipes,
}:
let
  pkgs = import nixpkgs {
    inherit system;
    config = {
      allowUnfree = true;
      cudaSupport = true;
      cudaCapabilities = [ "12.1a" ];
    };
    overlays = [ (import ./cuda-overlay.nix) ];
  };
  inherit (pkgs) lib rustPlatform;
  python = pkgs.python312.override {
    packageOverrides = final: prev: {
      nvidia-cutlass-dsl = prev.nvidia-cutlass-dsl.overridePythonAttrs (old: {
        # Nixpkgs already exposes the DSL through the libs-base package.
        postInstall = (old.postInstall or "") + ''
          rm "$out/${pkgs.python312.sitePackages}/nvidia_cutlass_dsl_packages.pth"
        '';
      });

      portalocker = prev.portalocker.overridePythonAttrs (_: {
        version = "4.4.2";
        src = pkgs.fetchPypi {
          pname = "portalocker";
          version = "4.4.2";
          hash = "sha256-eshbsqo8eHO/KsclhvxhVK+kZxrHhplKFmF6a3zLPl4=";
        };
        nativeBuildInputs = [ ];
        build-system = [ final.uv-build ];
        doCheck = false;
        meta.license = lib.licenses.bsd3;
      });

      # Qwen's checkpoint schema is tied to this Transformers release.
      transformers = prev.transformers.overridePythonAttrs (
        finalAttrs: _: {
          version = "5.23.0";
          src = pkgs.fetchPypi {
            pname = "transformers";
            inherit (finalAttrs) version;
            hash = "sha256-GdZHpNXZA6fGRMpc3i2G78Pd59jGh655iIBv8iBe+nE=";
          };
        }
      );

      flashinfer-python = prev.flashinfer-python.overridePythonAttrs (old: {
        version = "0.7.3";
        src = pkgs.fetchFromGitHub {
          owner = "local-inference-lab";
          repo = "flashinfer";
          rev = "5aaca4232f3403fdaffb1e87e61d164f2a136aff";
          fetchSubmodules = true;
          hash = "sha256-8Z/utFnJjyLbPJeLlPIHP/yXNvh1205tjKSkBYnYnCQ=";
        };
        patches = [ ./flashinfer-w8a8-mxfp8-allocate.patch ];
        dependencies = old.dependencies ++ [
          final.filelock
          final.portalocker
        ];
      });
    };
  };
  py = python.pkgs;

  heliopause = py.buildPythonPackage {
    pname = "flare-heliopause";
    version = "0.1.0";
    pyproject = true;
    inherit src;
    sourceRoot = "source/heliopause";
    dontUseCmakeConfigure = true;
    cargoDeps = rustPlatform.importCargoLock {
      lockFile = src + "/heliopause/Cargo.lock";
      outputHashes = {
        "deepseek-recipe-0.2.0" = "sha256-cmZpbO+W4IkX6zhj6xSlhiNar/kDFX8LGG+CsFaPUcE=";
        "tinymp4-0.1.0" = "sha256-ZxjeipIrEAkBY0hMi4UgB+iV9pFDFEtaz80cXaMHrSU=";
      };
    };
    build-system = [ rustPlatform.maturinBuildHook ];
    nativeBuildInputs = with pkgs; [
      cargo
      rustc
      cmake
      nasm
      pkg-config
      protobuf
      addDriverRunpath
      rustPlatform.cargoSetupHook
    ];
    buildInputs = with pkgs; [
      liburing
      openssl
      oniguruma
      zstd
    ];
    pythonImportsCheck = [ "flare_heliopause" ];
  };

  ignition = py.buildPythonPackage {
    pname = "ignition";
    version = "0.1.0";
    pyproject = true;
    inherit src;
    build-system = [ py.setuptools ];
    dependencies = [
      heliopause
    ]
    ++ (with py; [
      accelerate
      cryptography
      cuda-bindings
      cuda-tile
      flashinfer-python
      huggingface-hub
      pillow
      protobuf
      rich
      safetensors
      tokenizers
      torch
      torchvision
      transformers
    ]);
  };

  recipePackage = py.buildPythonPackage {
    pname = "hyperflare-recipes";
    version = "0.1.0";
    pyproject = true;
    src = recipes;
    patches = [ ./recipes-triton39.patch ];
    postPatch = ''
      substituteInPlace pyproject.toml --replace-fail '"ignition[prepare]"' '"ignition"'
    '';
    build-system = [ py.setuptools ];
    dependencies = [ ignition ];
    pythonImportsCheck = [ "hyperflare_recipes.cli" ];
  };

  toolkit = py.flashinfer-python.cudaHome;
  exporter = lib.getExe' recipePackage "ignition";
in
pkgs.writeShellApplication {
  name = "ignition";
  meta.description = "Export Hyperflare cores with Nixpkgs PyTorch and CUDA";
  # Runs the recipe CUDA tests and kernel profiling against the same Python stack
  # the exporter uses.
  passthru = {
    inherit (pkgs) cudaPackages;
    testEnv = python.withPackages (ps: [
      recipePackage
      # The recipes' `test` extra.
      ps.pytest
      ps.tiktoken
    ]);
  };
  runtimeInputs = [
    pkgs.cudaPackages.backendStdenv.cc
    pkgs.ninja
    pkgs.pkg-config
  ];
  text = ''
    export CUDA_HOME="''${CUDA_HOME:-${toolkit}}"
    export PKG_CONFIG_PATH="${lib.getDev pkgs.liburing}/lib/pkgconfig''${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    export NIX_LDFLAGS="-rpath ${lib.getLib pkgs.liburing}/lib ''${NIX_LDFLAGS:-}"
    export LIBRARY_PATH="$CUDA_HOME/lib/stubs''${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export TRITON_PTXAS_PATH="''${TRITON_PTXAS_PATH:-$CUDA_HOME/bin/ptxas}"
    export FLASHINFER_CUDA_ARCH_LIST="''${FLASHINFER_CUDA_ARCH_LIST:-12.1a}"
    if command -v nixglhost >/dev/null; then
      exec nixglhost -- ${exporter} "$@"
    fi
    exec ${exporter} "$@"
  '';
}
