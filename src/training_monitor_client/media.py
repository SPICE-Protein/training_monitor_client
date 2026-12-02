# SPDX-License-Identifier: AGPL-3.0-or-later

"""Media types for the formats the dashboard can actually render.

The OS mime table disagrees across macOS and Linux and knows nothing about
`.glb`, so the suffixes the viewers handle are spelled out here. Anything
else falls back to the stdlib guess, then to a download.
"""
from __future__ import annotations

import mimetypes
import os

# Molecule files are chemical/*, meshes are model/*; the run page picks a
# viewer from the type, not from the media key.
MIME_BY_SUFFIX = {
    ".pdb": "chemical/x-pdb",
    ".ent": "chemical/x-pdb",
    ".cif": "chemical/x-cif",
    ".mmcif": "chemical/x-cif",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".obj": "model/obj",
    ".stl": "model/stl",
    ".ply": "application/ply",
}


def mime_for(path: str) -> str:
    suffix = os.path.splitext(path)[1].lower()
    return MIME_BY_SUFFIX.get(
        suffix, mimetypes.guess_type(path)[0] or "application/octet-stream")
