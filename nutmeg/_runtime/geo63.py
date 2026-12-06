"""Test 63 C': the teacher-forcing geometry also carries the species classes (geo['c63cls'] [B, Mb] long), which the count
encoder (canonical slot order) and the chooser's cross-entropy need. Process-local wrapper of geofast33.geometry; idempotent.
Models without the chooser ignore the key."""
from __future__ import annotations

_installed = {}


def install_geometry(GF):
    if _installed.get(id(GF)):
        return
    base = GF.geometry

    def geometry(bt, Mb, rule=None, switch=False):
        geo = base(bt, Mb, rule, switch)
        geo['c63cls'] = bt['classes'][:, :Mb].long()
        return geo
    GF.geometry = geometry
    _installed[id(GF)] = True
