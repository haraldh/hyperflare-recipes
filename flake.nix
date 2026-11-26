{
  description = "Local development shell for hyperflare-recipes on NixOS";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };
      # PyTorch comes from the cu132 index, so extensions built against it
      # (xmoe) use the matching toolkit.
      cuda = pkgs.cudaPackages_13_2;
      cudaToolkit = pkgs.symlinkJoin {
        name = "cuda-toolkit-13.2";
        # Redistributable CUDA packages split headers, libraries and tools
        # into separate outputs; the join needs all but the static archives.
        paths = pkgs.lib.concatMap (p: map (o: p.${o}) (pkgs.lib.remove "static" p.outputs)) (with cuda; [
          cuda_nvcc
          cuda_crt
          libnvvm
          cuda_cudart
          cccl
          cuda_cuobjdump
          cuda_nvrtc
          cuda_profiler_api
          libcublas
          libcurand
          libcusparse
          libcusolver
        ]);
      };
      # cliecy's DeepSeek V4.1 EXL3 runtime overlay at 4d8987a3: the source of the
      # xmoe kernels (tools/build_xmoe.py) and of the vLLM EXL3 plugin that the
      # sharding tests compare against.
      dsv41-exl3-overlay = pkgs.stdenvNoCC.mkDerivation {
        pname = "dsv41-exl3-overlay";
        version = "0-unstable-2026-10-18";
        src = pkgs.fetchurl {
          url = "https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-EXL3-3bpw-2xRTXPRO6000/resolve/4d8987a359ac7acd1ab3c1c97a898e5ae3db5d05/runtime/dsv41-exl3-overlay.tar.zst";
          # = runtime/SHA256SUMS in that repo
          hash = "sha256-/ciTAEPQoddAafCpghRk+Yf303sW/MAO/dqP3Wqx7vY=";
        };
        nativeBuildInputs = [ pkgs.zstd ];
        unpackPhase = ''
          mkdir overlay
          zstd -dc "$src" | tar -x -C overlay --no-same-owner
        '';
        dontConfigure = true;
        dontBuild = true;
        dontFixup = true;
        installPhase = ''
          mkdir -p "$out"
          cp -r overlay/rootfs overlay/recipe "$out"/
        '';
      };
    in
    {
      packages.${system}.dsv41-exl3-overlay = dsv41-exl3-overlay;

      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          uv
          python312
          # flare-heliopause and flare-cli (Rust)
          cargo
          rustc
          gcc
          cmake
          nasm
          perl
          pkg-config
          protobuf
          libjpeg_turbo
          openssl
          liburing
          ninja
          cudaToolkit
        ];
        CUDA_HOME = "${cudaToolkit}";
        # tools/build_xmoe.py --overlay and the vLLM EXL3 comparison tests.
        FLARE_EXL3_OVERLAY = "${dsv41-exl3-overlay}";
        # turbojpeg-sys's vendored libjpeg-turbo build fails under this CMake;
        # link the packaged library instead.
        TURBOJPEG_SOURCE = "explicit";
        TURBOJPEG_DYNAMIC = "1";
        TURBOJPEG_LIB_DIR = "${pkgs.libjpeg_turbo.out}/lib";
        TURBOJPEG_INCLUDE_DIR = "${pkgs.libjpeg_turbo.dev}/include";
        # uv builds against the interpreter from this shell.
        UV_PYTHON = "${pkgs.python312}/bin/python3";
        UV_PYTHON_DOWNLOADS = "never";
        # Triton finds libcuda through /sbin/ldconfig, which NixOS lacks.
        TRITON_LIBCUDA_PATH = "/run/opengl-driver/lib";
        shellHook = ''
          # Prebuilt wheels (torch, flashinfer) and libcuda need the driver
          # libraries and a glibc-compatible loader path on NixOS.
          export LD_LIBRARY_PATH=/run/opengl-driver/lib:${pkgs.stdenv.cc.cc.lib}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
          # b12x compiles its native loader at runtime and links -lcuda.
          export LIBRARY_PATH=/run/opengl-driver/lib''${LIBRARY_PATH:+:$LIBRARY_PATH}
        '';
      };
    };
}
