import os
import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

__version__ = "0.0.1"

use_openmp = sys.platform != "darwin"

extra_args = [
    "-std=c++17",
    "-march=native",
    "-O3",
]

extra_link_args = []

if use_openmp:
    extra_args.append("-fopenmp")
    extra_link_args.append("-fopenmp")

if sys.platform == "darwin":
    extra_args += [
        "-mmacosx-version-min=10.9",
        "-stdlib=libc++",
    ]
    os.environ["LDFLAGS"] = "-mmacosx-version-min=10.9"

ext_modules = [
    Pybind11Extension(
        "FalconnLite",
        [
            "python/python_wrapper.cpp",
            "src/FalconnLite.cpp",
            "src/Utilities.cpp",
            "src/fht.c",
            "src/fast_copy.c",
        ],
        define_macros=[("VERSION_INFO", __version__)],
        extra_compile_args=extra_args,
        extra_link_args=extra_link_args,
        include_dirs=[
            "src",
            "/usr/include/eigen3",
            "/usr/local/include/eigen3",
            "/usr/include/pybind11",
            "/usr/local/include/pybind11",
            "libs",
        ],
    ),
]

setup(
    name="FalconnLite",
    version=__version__,
    description="Anonymous supplementary source code.",
    license="MIT",
    keywords="approximate nearest neighbor, random projection",
    ext_modules=ext_modules,
    extras_require={"test": ["pytest"]},
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
    python_requires=">=3.7",
)