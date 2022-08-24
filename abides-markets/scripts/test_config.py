from abides_markets.configs import rmsc03 as config
from abides_core import abides
import sys

import gc
import sys


def get_obj_size(obj):
    marked = {id(obj)}
    obj_q = [obj]
    sz = 0

    while obj_q:
        sz += sum(map(sys.getsizeof, obj_q))

        # Lookup all the object referred to by the object in obj_q.
        # See: https://docs.python.org/3.7/library/gc.html#gc.get_referents
        all_refr = ((id(o), o) for o in gc.get_referents(*obj_q))

        # Filter object that are already marked.
        # Using dict notation will prevent repeated objects.
        new_refr = {
            o_id: o
            for o_id, o in all_refr
            if o_id not in marked and not isinstance(o, type)
        }

        # The new obj_q will be the ones that were not marked,
        # and we will update marked with their ids so we will
        # not traverse them again.
        obj_q = new_refr.values()
        marked.update(new_refr.keys())

    return sz


reg_config = config.build_config(
    end_time="09:35:00",
    book_logging=True,
    book_log_depth=10,
    exchange_log_orders=None,
    log_orders=None,
)
light_config = config.build_config(
    end_time="09:35:00",
    book_logging=True,
    book_log_depth=10,
    exchange_log_orders=None,
    log_orders=None,
    num_noise_agents=1,
)

print("reg_config size", get_obj_size(reg_config))
print("light_config size", get_obj_size(light_config))

end_state = abides.run(reg_config)
light_end_state = abides.run(light_config)


print("end_state size", get_obj_size(end_state))
print("light_end_state size", get_obj_size(light_end_state))
