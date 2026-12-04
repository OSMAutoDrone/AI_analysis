"""Checks, and installs, the Python packages the plugin needs but QGIS does not ship."""
import importlib
import importlib.util
import os
import site
import sys

# Import name -> pip package name.
REQUIRED_PACKAGES = {
    "onnxruntime": "onnxruntime",
    "rasterio": "rasterio",
    "overpy": "overpy",
    "mercantile": "mercantile",
    "geopandas": "geopandas",
    "scipy": "scipy",
    "PIL": "pillow",
}


def missing_packages():
    return [pip_name for module, pip_name in REQUIRED_PACKAGES.items()
            if importlib.util.find_spec(module) is None]


def qgis_python():
    """Returns the Python interpreter QGIS runs on, or None if it cannot be found.

    Inside QGIS, sys.executable is QGIS itself (qgis-bin.exe on Windows), not Python:
    the interpreter sits in sys.exec_prefix.
    """
    for name in ("python.exe", os.path.join("bin", "python3"), os.path.join("bin", "python")):
        path = os.path.join(sys.exec_prefix, name)
        if os.path.isfile(path):
            return path
    return None


def numpy_pin():
    # QGIS's GDAL bindings are built against its own numpy: pip must not replace it.
    import numpy
    return f"numpy=={numpy.__version__}"


def pip_install_args(packages):
    """pip arguments installing packages for the current user.

    --user installs into the user's site-packages, so no administrator rights are needed
    (QGIS's own folder is usually under Program Files).
    """
    return ["-m", "pip", "install", "--user", "--disable-pip-version-check", *packages, numpy_pin()]


def install_command(packages):
    """Equivalent command for a manual install from the OSGeo4W Shell."""
    return "python " + " ".join(f'"{a}"' if "=" in a or "<" in a else a for a in pip_install_args(packages))


def refresh_import_paths():
    """Makes packages installed during this session importable without restarting QGIS.

    Python adds the user site-packages folder to sys.path at startup only if it exists:
    on a first install it is created afterwards.
    """
    user_site = site.getusersitepackages()
    if site.ENABLE_USER_SITE and os.path.isdir(user_site) and user_site not in sys.path:
        site.addsitedir(user_site)
    importlib.invalidate_caches()
