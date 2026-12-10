final: prev: {
  cudaPackages = prev.cudaPackages.overrideScope (
    _cudaFinal: cudaPrev: {
      # Use the immutable commit archive for this release.
      nccl = cudaPrev.nccl.overrideAttrs {
        src = final.fetchFromGitHub {
          owner = "NVIDIA";
          repo = "nccl";
          rev = "351f33fd087e0c4d0cfb99f1c61dc13da7996c28";
          hash = "sha256-ctg/DykkzQHdHBXsLQGvzmIA0GDVLVqsa0lNzh/QZ0A=";
        };
      };
    }
  );
}
