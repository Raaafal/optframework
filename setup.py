"""Build hook kept beside pyproject.toml for one reason: ``optframework/_kl.py``, once fetched
by ``python -m optframework.fetch_kl``, must never be packaged. Its upstream specifies no
license, so a wheel or install built after the fetch would redistribute it. setuptools packages
every module of a package, so the module is filtered out here; MANIFEST.in keeps it out of
source distributions. All metadata lives in pyproject.toml."""
from setuptools import setup
from setuptools.command.build_py import build_py

UNDISTRIBUTABLE = {("optframework", "_kl")}


class BuildPy(build_py):
    def find_package_modules(self, package, package_dir):
        return [m for m in super().find_package_modules(package, package_dir)
                if (m[0], m[1]) not in UNDISTRIBUTABLE]


setup(cmdclass={"build_py": BuildPy})
