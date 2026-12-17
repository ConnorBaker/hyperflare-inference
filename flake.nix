{
  description = "Hyperflare native inference server";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/master";
    recipes = {
      url = "github:local-inference-lab/hyperflare-recipes/695fd325b7fad207efd6e8490ad03e69baeb2506";
      flake = false;
    };
    flashinfer = {
      url = "git+https://github.com/local-inference-lab/flashinfer.git?rev=d7013292938f0a2c4276254346e11776106613b3&submodules=1";
      flake = false;
    };
  };

  outputs =
    {
      nixpkgs,
      recipes,
      flashinfer,
      ...
    }:
    let
      forLinux = nixpkgs.lib.genAttrs [
        "aarch64-linux"
        "x86_64-linux"
      ];

      artifacts = forLinux (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          inherit (pkgs) lib;

          flare = pkgs.rustPlatform.buildRustPackage {
            pname = "flare-inference";
            version = "0.6.1";

            src = lib.fileset.toSource {
              root = ./.;
              fileset = lib.fileset.unions [
                ./eos
                ./flare
                ./flare-cli
                ./helios
                ./selene
                ./selene-manager
                ./packaging/debian/flare.1
                ./LICENSE
                ./NOTICE
              ];
            };

            cargoRoot = "flare-cli";
            buildAndTestSubdir = "flare-cli";
            cargoHash = "sha256-O9zGBtoQT7RajNfOlvnqPT8GRaaUdEvMl3uk6zpKLZE=";
            cargoBuildFlags = [
              "--bin"
              "flare"
            ];

            nativeBuildInputs = [
              pkgs.addDriverRunpath
              pkgs.cmake
              pkgs.nasm
              pkgs.pkg-config
              pkgs.protobuf
            ];
            nativeCheckInputs = [ pkgs.util-linux ];
            buildInputs = [
              pkgs.oniguruma
              pkgs.zstd
            ]
            ++ lib.optionals pkgs.stdenv.hostPlatform.isAarch64 [ pkgs.rdma-core ];

            # Flare opens the driver and the Spark RDMA library at runtime.
            postFixup = ''
              addDriverRunpath "$out/bin/flare"
              ${lib.optionalString pkgs.stdenv.hostPlatform.isAarch64 ''
                patchelf --add-rpath "${lib.getLib pkgs.rdma-core}/lib" "$out/bin/flare"
              ''}
            '';

            postInstall = ''
              install -Dm644 LICENSE "$out/share/doc/flare/LICENSE"
              install -Dm644 NOTICE "$out/share/doc/flare/NOTICE"
              install -Dm644 helios/licenses/PyTorch.txt "$out/share/doc/flare/licenses/PyTorch.txt"
              install -Dm644 packaging/debian/flare.1 "$out/share/man/man1/flare.1"
            '';

            meta = {
              description = "Native server for prepared Hyperflare model cores";
              license = lib.licenses.asl20;
              mainProgram = "flare";
              platforms = [ system ];
            };
          };

          flare-app = pkgs.writeShellApplication {
            name = "flare";
            inherit (flare) meta;
            text = ''
              server=${lib.getExe flare}
              if command -v nixglhost >/dev/null; then
                exec nixglhost -- "$server" "$@"
              fi
              exec "$server" "$@"
            '';
          };

          serve-fp4-local = pkgs.writeShellApplication {
            name = "flare-serve-fp4-local";
            meta.description = "Serve the GB10 Qwen FP4-Local core";
            text = ''
              exec ${lib.getExe flare-app} run local-inference-lab/Qwen3.8-Flash-Next-FLARE \
                --revision gb10 --gpus 0 --host 127.0.0.1 --port 18080 \
                --embedding-table-storage disk "$@"
            '';
          };

          mkApp = program: {
            type = "app";
            program = lib.getExe program;
            meta.description = program.meta.description;
          };
          sparkOnly = lib.optionalAttrs pkgs.stdenv.hostPlatform.isAarch64;
          ignition = import ./nix/ignition.nix {
            inherit
              nixpkgs
              system
              recipes
              flashinfer
              ;
            src = lib.fileset.toSource {
              root = ./.;
              fileset = lib.fileset.unions [
                ./pyproject.toml
                ./LICENSE
                ./NOTICE
                ./ignition
                ./heliopause
                ./helios
                ./selene
                ./selene-manager
                ./eos
              ];
            };
          };
        in
        {
          packages = {
            default = flare;
            inherit flare;
          }
          // sparkOnly { inherit serve-fp4-local ignition; };

          apps = {
            default = mkApp flare-app;
            flare = mkApp flare-app;
          }
          // sparkOnly {
            ignition = mkApp ignition;
            serve-fp4-local = mkApp serve-fp4-local;
          };
        }
      );
    in
    {
      packages = builtins.mapAttrs (_: system: system.packages) artifacts;
      apps = builtins.mapAttrs (_: system: system.apps) artifacts;
    };
}
