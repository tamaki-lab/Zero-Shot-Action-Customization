import common.lora as _common_lora
from common.lora import *  # noqa: F401, F403
from common.lora import _find_modules_v3  # noqa: F401

_common_lora._find_modules = _find_modules_v3
_find_modules = _find_modules_v3
