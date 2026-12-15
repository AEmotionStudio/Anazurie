//! The Æmotion Studio logo and the 3DStudio wordmark, as half-block text.
//! Made by `scripts/logo-to-text.py` from `docs/img/aemotion-logo.png`;
//! run it again to change them.

/// The Æmotion Studio ring, 28 columns wide.
pub const LOGO: [&str; 14] = [
    "           ▄▄▄▄▄▄",
    "       ▄▄███▀▀▀▀███▄▄",
    "     ▄██▀         ▀▀██▄",
    "   ▄██▀  ███████████████",
    "  ▄██▀  ███▀ ███▀▀▀▀▀▀▀██",
    "  ██▀  ███▀  ███       ███",
    "  ██  ▄██▀   █████████████",
    "  ██ ▄███▄▄▄▄███▀▀▀▀▀▀▀▀██",
    "  ██████████████       ███",
    "   ████      ███▄▄▄▄▄▄▄██",
    "   ▀███      ███████████",
    "     ▀██▄▄        ▄▄██▀",
    "       ▀▀████▄▄████▀▀",
    "            ▀▀▀▀",
];

/// "3D" of the wordmark.
pub const WORD_3D: [&str; 4] = [
    "████▄ ████▄",
    " ▄▄██ ██ ██",
    " ▀▀██ ██ ██",
    "████▀ ████▀",
];

/// "STUDIO" of the wordmark.
pub const WORD_STUDIO: [&str; 4] = [
    "▄████ ██████ ██ ██ ████▄ ██ ▄███▄",
    "██▄▄    ██   ██ ██ ██ ██ ██ ██ ██",
    " ▀▀██   ██   ██ ██ ██ ██ ██ ██ ██",
    "████▀   ██   ▀███▀ ████▀ ██ ▀███▀",
];
