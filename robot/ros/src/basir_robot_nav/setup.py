from setuptools import setup

PACKAGE = "basir_robot_nav"
setup(
    name=PACKAGE,
    version="0.1.0",
    packages=[PACKAGE],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PACKAGE}"]),
        (f"share/{PACKAGE}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "console_scripts": [
            "scan = basir_robot_nav.scan:main",
            "base = basir_robot_nav.base:main",
            "ground_truth_check = basir_robot_nav.ground_truth_check:main",
        ]
    },
)
