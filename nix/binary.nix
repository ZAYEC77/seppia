{
  lib,
  stdenvNoCC,
  stdenv,
  fetchurl,
  autoPatchelfHook,
  autoAddDriverRunpath,
  makeWrapper,
  callPackage,
  variant ? "cu134",
}:

let
  version = "0.8.2";
  hashes = {
    cu128 = "e5bb9c3ad2385de796e90ed9fc5807f1f016b96e7c6b4c43e1aa5161f39c2938";
    cu134 = "64d8d86099f571b8aab4d3b9b6baeab328248407d869c33b0d6fe1760e4b6429";
  };
in
stdenvNoCC.mkDerivation {
  pname = "seppia-bin-${variant}";
  inherit version;

  src = fetchurl {
    url = "https://github.com/sfumato-ai/seppia/releases/download/v${version}/seppia-linux-x86_64-${variant}.tar.gz";
    sha256 = hashes.${variant};
  };

  sourceRoot = ".";
  nativeBuildInputs = [ autoPatchelfHook autoAddDriverRunpath makeWrapper ];
  buildInputs = [ stdenv.cc.cc.lib ];
  dontConfigure = true;
  dontBuild = true;
  # The release is already optimized and stripped by upstream.
  dontStrip = true;

  installPhase = ''
    runHook preInstall
    mkdir -p "$out"
    cp -a bin lib LICENSE THIRD_PARTY_NOTICES.txt "$out/"
    runHook postInstall
  '';

  preFixup = ''
    addAutoPatchelfSearchPath "$out/lib"
  '';
  postFixup = callPackage ./runtime.nix { };

  meta = {
    description = "Seppia official prebuilt CUDA ${variant} release";
    homepage = "https://github.com/sfumato-ai/seppia";
    license = lib.licenses.unfree;
    mainProgram = "seppia";
    platforms = [ "x86_64-linux" ];
  };
}
