.. _install:

Installing ABIDES
=================

1. Download the ABIDES source code, either directly from GitHub or with git:

    .. code-block:: bash

        git clone https://github.com/jpmorganchase/abides-jpmc-public

    **Note:** The latest stable version is contained within the `main` branch.

2. Install the python package requirements:

    .. code-block:: bash

        pip install -r requirements.txt

3. Install the ABIDES package:

    .. code-block:: bash

        python abides-core/setup.py install
