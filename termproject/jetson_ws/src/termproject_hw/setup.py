import os
from glob import glob

from setuptools import find_packages, setup

package_name = "termproject_hw"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Team 7",
    maintainer_email="team7@example.com",
    description="Term project Jetson hardware nodes (arm_io, top_camera_publisher)",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "arm_io = termproject_hw.arm_io:main",
            "top_camera_publisher = termproject_hw.top_camera_publisher:main",
        ],
    },
)
