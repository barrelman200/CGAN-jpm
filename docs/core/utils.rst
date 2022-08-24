.. _utils:

Utils
=====

General purpose utility functions for the simulator, attached to no particular class.
Available to any agent or other module/utility.  Should not require references to
any simulator object (kernel, agent, etc).

.. autofunction:: abides_core.utils.get_wake_time

Timestamp Conversion Helper Functions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Timestamps in ABIDES are stored as integers representing nanoseconds for performance
reasons (aliased to ``NanosecondTime``). These following functions help with conversions
to and from this format:

.. autofunction:: abides_core.utils.fmt_ts
.. autofunction:: abides_core.utils.str_to_ns
.. autofunction:: abides_core.utils.datetime_str_to_ns
.. autofunction:: abides_core.utils.ns_date
