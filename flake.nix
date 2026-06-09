{
  description = "Development environment for Hex-Piderix kinematics simulation";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
    utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, utils }:
    utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };
        pythonEnv = pkgs.python3.withPackages (ps: with ps; [
          numpy
          matplotlib
          # tkinter is required by matplotlib on some platforms for the interactive 3D window
          tkinter 
        ]);
      in
      {
        devShells.default = pkgs.mkShell {
          buildInputs = [ pythonEnv ];

          shellHook = ''
            echo "========================================================="
            echo " 🕷️  Welcome to the Hex-Piderix Kinematics Environment  🕷️ "
            echo " Available packages: python3, numpy, matplotlib"
            echo "========================================================="
          '';
        };
      }
    );
}
