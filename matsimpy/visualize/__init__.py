"""Simple web viewer for Crystal and Molecule (layer 2).

``view(structure)`` displays a structure in a Jupyter notebook;
``write_html(structure, path)`` writes a self-contained page that opens offline
in a browser; ``scene(structure)`` is the data both draw. Ball-and-stick with
element colours, covalent-radius bonds, the unit cell and optional element
labels; rotate and zoom with the mouse.
"""

from .html import StructureView, to_html, view, write_html
from .scene import covalent_radius, find_bonds, scene

__all__ = ["StructureView", "covalent_radius", "find_bonds", "scene", "to_html", "view", "write_html"]
