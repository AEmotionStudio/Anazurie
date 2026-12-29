#!/usr/bin/env bash
# Install Anazurie and start it. This is all there is to run:
#
#   curl -fsSL https://raw.githubusercontent.com/AEmotionStudio/Anazurie/main/install.sh | bash
#
# or, in a copy of the folder you already have, ./install.sh. Safe to run again; what is there already is kept.
#
# It gets the missing programs (uv, Node.js, pnpm, Rust) into the folder .programs beside this file, builds
# Anazurie, puts it into the applications menu, starts it and opens the page. Models are chosen there, not here.
# Only when git, curl, a C++ compiler, xz or the OpenGL libraries are missing does it ask for your password, to install those.
#
#   --no-start       install only
#   --no-menu        no entry in the applications menu
#   ANAZURIE_DIR     where the folder goes when it is fetched (default: ~/Anazurie)
set -euo pipefail

say() { printf '\n\033[1;36m━━\033[0m %s\n' "$*"; }
stop() { printf '\n%s\n' "$*" >&2; exit 1; }

# All of it is one function, so that a download that breaks off halfway runs nothing.
main() {
  local start=1 menu=1 a
  for a in "$@"; do
    case $a in
      --no-start) start= ;;
      --no-menu) menu= ;;
      *) stop "install.sh does not know $a. It knows --no-start and --no-menu." ;;
    esac
  done
  [ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || stop "Anazurie runs on 64-bit Linux with an Intel or AMD processor; this is $(uname -s) on $(uname -m)."
  [ "$(id -u)" != 0 ] || [ -n "${ANAZURIE_AS_ROOT:-}" ] || stop "Run this as yourself, without sudo. It asks for your password only if it needs it."

  # Beside the rest of Anazurie, or alone?
  ROOT=
  if [ -f "${BASH_SOURCE[0]:-}" ]; then ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); fi
  if [ ! -f "$ROOT/scripts/programs.sh" ]; then ROOT=; fi

  system_programs
  if [ -z "$ROOT" ]; then
    ROOT=${ANAZURIE_DIR:-$HOME/Anazurie}
    # The second is an Anazurie from before there was an install.sh.
    if [ -f "$ROOT/scripts/programs.sh" ] || { [ -e "$ROOT/.git" ] && [ -f "$ROOT/scripts/studio.sh" ] && [ -d "$ROOT/app/server" ]; }; then
      say "Anazurie is in $ROOT already; updating it"
      git -C "$ROOT" pull --ff-only || echo "It could not be updated; going on with the version that is there." >&2
      [ -f "$ROOT/scripts/programs.sh" ] || stop "The version in $ROOT is too old for this. Bring it up to date with git pull, then run this again."
    else
      [ ! -e "$ROOT" ] || [ -z "$(ls -A "$ROOT")" ] || stop "$ROOT exists and is something else. Name another folder: ANAZURIE_DIR=/some/folder"
      say "Fetching Anazurie into $ROOT"
      git clone -q "${ANAZURIE_FROM:-https://github.com/AEmotionStudio/Anazurie.git}" "$ROOT"
    fi
  fi
  cd "$ROOT"
  ROOT=$PWD # ANAZURIE_DIR may be given from the folder one is in
  source scripts/programs.sh

  local p missing
  missing=$(lacks_ours)
  for p in $missing; do
    say "Getting $p"
    get_program "$p"
  done

  say "Building Anazurie (the first time takes a few minutes)"
  scripts/studio.sh --version
  if [ -n "$menu" ]; then scripts/menu.sh; fi

  if ! command -v nvidia-smi > /dev/null; then
    printf '\n%s\n' "NVIDIA's driver was not found. The page opens, but making a model needs an NVIDIA card and driver 580 or newer. Install it with your system's driver tool, then restart the computer." >&2
  fi
  say "Anazurie is installed in $ROOT"
  if [ -n "$menu" ]; then echo "Start it from your applications menu, or with: $(printf '%q' "$ROOT/scripts/studio.sh")"; fi
  if [ -n "$start" ]; then exec scripts/studio.sh serve --open < /dev/null; fi
}

# What only the system's package manager can give. Named and shown before the password is asked for.
system_programs() {
  local lack=() names=() p how sudo=sudo libraries
  for p in git curl c++ xz; do command -v "$p" > /dev/null || lack+=("$p"); done
  libraries=$(ldconfig -p 2> /dev/null || /sbin/ldconfig -p 2> /dev/null || true)
  # PyMeshLab, which NeDO uses, needs both; a desktop has at least the first.
  case $libraries in *libGL.so.1*libOpenGL.so.0* | *libOpenGL.so.0*libGL.so.1*) ;; *) lack+=(opengl) ;; esac
  if [ ${#lack[@]} = 0 ]; then return; fi
  if command -v apt-get > /dev/null; then how=apt
  elif command -v dnf > /dev/null; then how=dnf
  elif command -v pacman > /dev/null; then how=pacman
  elif command -v zypper > /dev/null; then how=zypper
  else stop "These are missing, and this system's package manager is not one install.sh knows: ${lack[*]}. Install them, then run this again."; fi
  for p in "${lack[@]}"; do
    case $how-$p in
      apt-c++) names+=(g++) ;;
      dnf-c++ | zypper-c++) names+=(gcc-c++) ;;
      pacman-c++) names+=(gcc) ;;
      apt-xz) names+=(xz-utils) ;;
      apt-opengl) names+=(libgl1 libopengl0) ;;
      dnf-opengl) names+=(libglvnd-glx libglvnd-opengl) ;;
      *-opengl) names+=(libglvnd) ;;
      *) names+=("$p") ;;
    esac
  done
  if [ "$(id -u)" = 0 ]; then sudo=; fi
  say "Your system needs these first: ${names[*]}. It may ask for your password."
  case $how in
    apt) $sudo apt-get update -q && $sudo apt-get install -y -q ca-certificates "${names[@]}" ;;
    dnf) $sudo dnf install -y "${names[@]}" ;;
    pacman) $sudo pacman -S --needed --noconfirm "${names[@]}" ;;
    zypper) $sudo zypper --non-interactive install "${names[@]}" ;;
  esac || stop "They could not be installed. Install ${names[*]} yourself, then run this again."
}

main "$@"
