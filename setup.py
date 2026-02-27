from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

# 定义 Cython 扩展模块
extensions = [
    Extension(
        "goai.engine.cython.board",
        ["goai/engine/cython/board.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=["-O3", "-ffast-math"]
    ),
    Extension(
        "goai.engine.nnue.network",
        ["goai/engine/nnue/network.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=["-O3", "-ffast-math"]
    )
]

setup(
    name="GoAI",
    version="0.1.0",
    author="GoAI Team",
    author_email="goai@example.com",
    description="Go AI Engine with NNUE",
    packages=["goai", "goai.engine", "goai.engine.nnue", "goai.utils"],
    ext_modules=cythonize(extensions),
    install_requires=[
        "cython>=0.29.0",
        "numpy>=1.18.0",
        "torch>=1.8.0"
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Cython",
        "Topic :: Games/Entertainment :: Board Games",
        "Topic :: Scientific/Engineering :: Artificial Intelligence"
    ]
)