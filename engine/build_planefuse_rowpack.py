import argparse
import os
from pathlib import Path
import subprocess
import sysconfig

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cxx', default=os.environ.get('CXX', 'c++'))
    args = parser.parse_args()
    source = Path(__file__).resolve().with_name('planefuse_rowpack.cpp')
    output = source.with_name('planefuse_rowpack_native' + sysconfig.get_config_var('EXT_SUFFIX'))
    subprocess.run([args.cxx, '-O3', '-std=c++17', '-shared', '-fPIC', '-fvisibility=hidden',
                    '-I' + sysconfig.get_path('include'), '-I' + str(Path(torch.__file__).parent / 'include'),
                    str(source), '-o', str(output)], check=True)
    print(output)


if __name__ == '__main__':
    main()
