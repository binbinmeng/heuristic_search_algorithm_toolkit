from setuptools import setup, find_packages

setup(
    name="heuristic-search-toolkit",
    version="1.0.0",
    author="AI Assistant",
    description="A comprehensive toolkit for heuristic search algorithms",
    #long_description=open("README.md").read(),
    #long_description_content_type="text/markdown",
    #url="https://github.com/yourusername/heuristic-search",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules"
    ],
    python_requires=">=3.7",
    install_requires=[
        "numpy>=1.21.0",
        "matplotlib>=3.5.0"
    ],
    keywords="search, pathfinding, a-star, dijkstra, heuristic, algorithm",
)